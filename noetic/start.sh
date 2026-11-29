#!/usr/bin/env bash
# Start the proven Noetic MID360s mapping commands in one supervised terminal.
set -eo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
case "${1:-}" in
    --go2) mode=go2 ;;
    --check-stop) mode=check ;;
    --status) mode=status ;;
    --native) mode=native ;;
    '') mode=lio ;;
    *) echo 'Usage: start.sh [--go2 | --native | --check-stop | --status]' >&2; exit 2 ;;
esac
if [[ ${GO2_START_CLEAN_ENV:-} != 1 ]]; then
    exec env -i HOME="$HOME" USER="${USER:-$(id -un)}" TERM="${TERM:-xterm}" \
        LANG=C.UTF-8 PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
        GO2_NATIVE_SOURCE="${GO2_NATIVE_SOURCE:-auto}" GO2_DDS_FILE="${GO2_DDS_FILE:-}" \
        GO2_ROBOT_URDF="${GO2_ROBOT_URDF:-}" GO2_BODY_FROM_LIDAR="${GO2_BODY_FROM_LIDAR:-}" \
        OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 GO2_START_CLEAN_ENV=1 \
        /bin/bash "$here/start.sh" "$@"
fi

setups=(/opt/ros/noetic/setup.bash "$HOME/mid360s_nk_noetic_ws/devel/setup.bash")
if [[ $mode == lio || $mode == go2 ]]; then setups+=("$HOME/mid360s_imu_noetic_ws/devel/setup.bash"); fi
for setup in "${setups[@]}"; do
    [[ -r $setup ]] || { echo "缺少 Noetic 环境：$setup" >&2; exit 1; }
    source "$setup" --extend
done
export ROS_MASTER_URI=http://127.0.0.1:11321 ROS_IP=127.0.0.1
unset ROS_HOSTNAME
if [[ $mode == status ]]; then
    if ! timeout 3s rosparam get /run_id >/dev/null 2>&1; then
        echo '请先在另一个终端启动 --go2 建图，再接入状态面板。' >&2
        exit 1
    fi
    exec /usr/bin/python3 -u "$here/mapping_status.py" --attach
fi
if [[ $mode == check ]]; then
    exec /usr/bin/python3 -u "$here/check_stop.py"
fi
files=("$HOME/go2_model_live.pyz" "$here/dense_map.py" "$here/bridge_topics.json" "$here/foxglove_endpoint.py" "$here/display_map_frame.py"
       "$here/../navigation/obstacle_view.py" "$here/../navigation/driver_geometry.py" "$here/mapping_front_filter.py"
       "$here/surveyed_corridor.py" "$here/corridor_recorder.py"
       "$here/native_lio_seed.py" "$here/native_cloud.py" "$here/native_mount.py"
       "$here/native_inspect_tf.py" "$here/mount_setup.py" "$here/check_returns.py")
if [[ $mode == native || $mode == go2 ]]; then
    files+=("$here/native_odom.sh" "$here/native_odom.py" "$here/native_sensor_clock.py"
            "$here/native_model.py" "$here/native_cloud.py" "$here/native_mount.py" "$here/native_inspect_tf.py" "$here/check_returns.py")
fi
if [[ $mode == go2 ]]; then
    files+=("$here/mapping_status.py" "$here/status_input.py" "$here/native_lio_seed.py" "$here/go2_lio_nodes.launch" "$here/d435_camera.py" "$here/mount_setup.py" "$here/lio_alignment.py")
fi
if [[ $mode != native ]]; then
    files+=("$here/live_detail.sh" "$here/local_detail.py" "$here/motion_watch.py" "$here/model_tf.py"
            "$here/mapping_obstacles.py" "$here/mapping_ground.py"
            "$HOME/go2_farm_ground/start_ground.sh")
    lio_share=$(rospack find lio_sam)
    files+=("$lio_share/config/paramsLivoxIMU.yaml")
fi
for file in "${files[@]}"; do
    [[ -r $file ]] || { echo "缺少启动文件：$file" >&2; exit 1; }
done
driver_config=$(roslaunch --dump-params livox_ros_driver2 msg_MID360s.launch | \
    /usr/bin/python3 "$here/../navigation/driver_geometry.py" --launch-config-path)
driver_geometry=$(/usr/bin/python3 "$here/../navigation/driver_geometry.py" "$driver_config")
mkdir -p "$HOME/.ros"
exec 9>"$HOME/.ros/go2_one_command_start.lock"
flock -n 9 || { echo '本启动脚本已经运行，请查看原启动窗口。' >&2; exit 1; }

expected_nodes=$(roslaunch --nodes livox_ros_driver2 msg_MID360s.launch)
if [[ $mode != native ]]; then
    expected_nodes+=$'\n'$(roslaunch --nodes lio_sam module_loam.launch)
fi
state=$(/usr/bin/python3 - "$expected_nodes" "$driver_config" <<'PY'
from ipaddress import IPv4Address
import json
import socket
import sys
from xmlrpc.client import Error, ServerProxy

try:
    with open(sys.argv[2], encoding="utf-8") as stream:
        config = json.load(stream)
    sections = [value for key, value in config.items() if key.lower() == "mid360s"]
    if len(sections) != 1 or len(config["lidar_configs"]) != 1:
        raise ValueError("需要一套 Mid360s 配置和一个雷达 IP")
    addresses = {row["host_ip"] for row in sections[0]["host_net_info"]}
    if len(addresses) != 1:
        raise ValueError("host_net_info 必须使用唯一主机 IP")
    host_ip = IPv4Address(addresses.pop())
    lidar_ip = IPv4Address(config["lidar_configs"][0]["ip"])
    if host_ip == lidar_ip or any(address.is_unspecified or address.is_multicast
                                  or address.is_loopback or address.is_reserved
                                  for address in (host_ip, lidar_ip)):
        raise ValueError("主机和雷达必须使用不同的 IPv4 单播地址")
except (OSError, KeyError, TypeError, ValueError) as exc:
    sys.exit("无法读取已安装雷达的网络配置 " + sys.argv[2] + "：" + str(exc))

socket.setdefaulttimeout(2)
caller = "/go2_start_check"
master = ServerProxy("http://127.0.0.1:11321")
try:
    code, message, graph = master.getSystemState(caller)
    if code != 1:
        sys.exit("ROS master 检查失败：" + message)
except ConnectionRefusedError:
    graph = None
except (OSError, ValueError, Error) as exc:
    sys.exit("11321 端口无法作为 ROS master 使用：" + str(exc))

if graph is not None:
    nodes = {node for group in graph for _, group_nodes in group for node in group_nodes}
    expected = set(sys.argv[1].split()) | {
        "/mid360s_imu_units", "/mid360s_attitude", "/go2_l1_style_dense",
        "/go2_ground_view", "/go2_mapping_obstacles", "/go2_live_model_view", "/go2_visual_model",
        "/go2_native_odom_bridge", "/go2_native_cloud", "/go2_native_model",
        "/go2_native_lio_seed", "/go2_d435_display", "/go2_display_map_frame",
        "/go2_mapping_front_filter",
    }
    topics = {
        "/livox/lidar", "/livox/imu", "/mid360s/imu_si", "/mid360s/imu_filtered",
        "/go2_mapping/lidar_front",
        "/lio_sam/mapping/odometry", "/lio_sam/mapping/cloud_registered_raw",
        "/go2_native/odometry", "/go2_native/registered_scan",
        "/go2_visual/dense_map", "/go2_visual/ground/dense_map",
        "/go2_visual/ground_full/scan", "/go2_visual/ground_full/dense_map",
        "/go2_visual/ground/scan", "/go2_visual/live/model_mesh",
    }
    expected.update(node for topic, publishers in graph[0] if topic in topics for node in publishers)
    expected.discard("/rosout")
    running = []
    for node in sorted(expected & nodes):
        try:
            code, _, uri = master.lookupNode(caller, node)
            if code == 1 and ServerProxy(uri).getPid(caller)[0] == 1:
                running.append(node)
        except (OSError, ValueError, Error):
            pass
    if running:
        sys.exit("这些旧建图或显示节点仍在运行。请在其原窗口 Ctrl+C 后再启动：\n" + "\n".join(running))

# A pre-existing Foxglove connection is reusable only after the protocol responds.
try:
    connection = socket.create_connection(("127.0.0.1", 8766), timeout=2)
except ConnectionRefusedError:
    bridge = "start"
except OSError as exc:
    sys.exit("无法检查 Foxglove 8766 端口：" + str(exc))
else:
    with connection:
        request = ("GET / HTTP/1.1\r\nHost: 127.0.0.1:8766\r\nUpgrade: websocket\r\n"
                   "Connection: Upgrade\r\nSec-WebSocket-Key: MDEyMzQ1Njc4OWFiY2RlZg==\r\n"
                   "Sec-WebSocket-Version: 13\r\nSec-WebSocket-Protocol: foxglove.websocket.v1\r\n\r\n")
        connection.sendall(request.encode("ascii"))
        response = b""
        try:
            while b"\r\n\r\n" not in response and len(response) < 8192:
                part = connection.recv(8192 - len(response))
                if not part:
                    break
                response += part
        except OSError as exc:
            sys.exit("8766 端口没有返回完整 Foxglove 协议响应：" + str(exc))
        response = response.lower()
    if b" 101 " not in response.split(b"\r\n", 1)[0] or b"foxglove.websocket.v1" not in response:
        sys.exit("8766 端口已占用，但没有响应 Foxglove 协议。请先处理该端口的旧进程。")
    associated = False
    if graph is not None:
        bridge_names = {"foxglove_bridge", "foxglove_nodelet_manager", "foxglove_bridge_nodelet_manager"}
        for node in sorted(nodes):
            if node.rsplit("/", 1)[-1] not in bridge_names:
                continue
            try:
                code, _, uri = master.lookupNode(caller, node)
                if code == 1 and ServerProxy(uri).getPid(caller)[0] == 1:
                    associated = True
                    break
            except (OSError, ValueError, Error):
                pass
    if not associated:
        sys.exit("8766 上的 bridge 未连接本次 ROS master 11321。请在其原窗口 Ctrl+C 后重启。")
    bridge = "reuse"
print("start" if graph is None else "reuse", bridge, host_ip, lidar_ip)
PY
)
read -r master_state bridge_state host_ip lidar_ip <<< "$state"
if pgrep -af '(^|/)livox_ros_driver2_node([[:space:]]|$)'; then
    echo '机器上还有 Livox 驱动进程，请先在原驱动窗口 Ctrl+C。' >&2
    exit 1
fi

ip link show dev eth0 >/dev/null || { echo '找不到雷达网卡 eth0。' >&2; exit 1; }
if ! ip -4 -o addr show dev eth0 | awk '{print $4}' | cut -d/ -f1 | grep -Fxq "$host_ip"; then
    sudo ip addr add "$host_ip/32" dev eth0
fi
host_route=" $(ip -4 route show exact "$lidar_ip/32") "
if [[ $host_route != *' dev eth0 '* || $host_route != *" src $host_ip "* || $host_route == *' via '* ]]; then
    sudo ip route replace "$lidar_ip/32" dev eth0 src "$host_ip"
fi

mkdir -p "$HOME/go2_mapping_runs"
run_dir=$(mktemp -d "$HOME/go2_mapping_runs/run_$(date +%Y%m%d_%H%M%S)_XXXX")
mkdir "$run_dir/dense"
printf '本次归档：%s\n稠密点云：%s/dense\n' "$run_dir" "$run_dir"
pids=()
names=()
master_pid=
start() {
    local name=$1
    shift
    echo "启动 $name，日志 $run_dir/$name.log"
    if [[ $name == B_native ]]; then
        # Give this child a process group but retain the terminal's sudo ticket.
        set -m
        "$@" >"$run_dir/$name.log" 2>&1 &
        child_pid=$!
        set +m
    else
        setsid "$@" >"$run_dir/$name.log" 2>&1 &
        child_pid=$!
    fi
    pids+=("$child_pid")
    names+=("$name")
}
shutdown() {
    local code=$? pid step active
    if [[ -n ${status_tail:-} ]]; then kill "$status_tail" 2>/dev/null || true; fi
    trap - EXIT INT TERM HUP
    echo "正在停止本次建图并关闭点云归档……"
    for pid in "${pids[@]}"; do
        [[ $pid == "$master_pid" ]] || kill -INT -- "-$pid" 2>/dev/null || true
    done
    for ((step=0; step<20; step++)); do
        active=0
        for pid in "${pids[@]}"; do
            [[ $pid == "$master_pid" ]] || ! kill -0 -- "-$pid" 2>/dev/null || active=1
        done
        (( active )) || break
        sleep 0.5
    done
    for pid in "${pids[@]}"; do
        [[ $pid == "$master_pid" ]] || kill -TERM -- "-$pid" 2>/dev/null || true
    done
    for ((step=0; step<10; step++)); do
        active=0
        for pid in "${pids[@]}"; do
            [[ $pid == "$master_pid" ]] || ! kill -0 -- "-$pid" 2>/dev/null || active=1
        done
        (( active )) || break
        sleep 0.5
    done
    for pid in "${pids[@]}"; do
        if [[ $pid != "$master_pid" ]]; then
            kill -KILL -- "-$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
        fi
    done
    if [[ -n $master_pid ]]; then
        kill -INT -- "-$master_pid" 2>/dev/null || true
        for ((step=0; step<20; step++)); do
            kill -0 -- "-$master_pid" 2>/dev/null || break
            sleep 0.5
        done
        kill -TERM -- "-$master_pid" 2>/dev/null || true
        sleep 0.2
        kill -KILL -- "-$master_pid" 2>/dev/null || true
        wait "$master_pid" 2>/dev/null || true
    fi
    if [[ -n ${camera_tmp:-} ]]; then rm -rf -- "$camera_tmp"; fi
    echo "本次数据保留在 $run_dir"
    exit "$code"
}
trap shutdown EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
check_alive() {
    local i
    for i in "${!pids[@]}"; do
        if ! kill -0 "${pids[i]}" 2>/dev/null; then
            if [[ ${names[i]} == H_detail || ${names[i]} == I_motion || ${names[i]} == J_camera || ${names[i]} == K_status || ${names[i]} == D_map_frame ]]; then
                echo "${names[i]} 辅助进程已退出；建图继续运行，请查看其日志。" >&2
                tail -n 12 "$run_dir/${names[i]}.log" >&2
                wait "${pids[i]}" 2>/dev/null || true
                unset 'pids[i]' 'names[i]'
                continue
            fi
            echo "${names[i]} 已退出，最近日志：" >&2
            tail -n 35 "$run_dir/${names[i]}.log" >&2
            exit 1
        fi
    done
}
declare -A progress_lines=([A_front_filter]=0 [E_ground]=0 [E_obstacles]=0 [F_dense]=0 [G_model]=0 [I_motion]=0)
declare -A progress_seen=()
show_progress() {
    local name count line
    for name in A_front_filter E_ground E_obstacles F_dense G_model I_motion; do
        [[ -f $run_dir/$name.log ]] || continue
        count=$(wc -l <"$run_dir/$name.log")
        if (( count > progress_lines[$name] )); then
            while IFS= read -r line; do
                case "$name:$line" in
                    E_ground:*地面已锁定*|G_model:*已发布贴地\ Go2\ 模型*)
                        if [[ -z ${progress_seen[$name]:-} ]]; then
                            printf '%s\n' "$line"
                            progress_seen[$name]=1
                        fi
                        ;;
                    I_motion:*) printf '%s\n' "$line" ;;
                    A_front_filter:*) printf '%s\n' "$line" ;;
                    E_obstacles:*随行地面*) printf '%s\n' "$line" ;;
                    F_dense:*Dense:*scans\ saved*) printf '%s\n' "$line" ;;
                esac
            done < <(sed -n "$((progress_lines[$name]+1)),${count}p" "$run_dir/$name.log")
            progress_lines[$name]=$count
        fi
    done
}
wait_topic() {
    local topic=$1
    until timeout 15s rostopic echo -n 1 "$topic" > /dev/null 2>&1; do
        check_alive
        show_progress
        echo "仍在等待 $topic，节点仍运行，继续等待……"
    done
    check_alive
    echo "已收到 $topic"
}

if [[ $master_state == start ]]; then
    start master roscore -p 11321
    master_pid=$child_pid
    until timeout 3s rosparam list >/dev/null 2>&1; do check_alive; sleep 1; done
else
    echo '复用现有 ROS master 11321。'
fi
if [[ $master_state == reuse ]] && [[ $(rosparam get /use_sim_time 2>/dev/null || true) == true ]]; then
    echo '现有 ROS master 使用仿真时钟。请在原会话结束后重新启动实机建图。' >&2
    exit 1
fi
rosparam set /go2_driver_geometry "$driver_geometry"
if [[ $bridge_state == start ]]; then
    bridge_args=(port:=8766)
    display_topics=$(/usr/bin/python3 -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))))' "$here/bridge_topics.json")
    if [[ $mode == go2 ]]; then
        # Exclude internal feature packets, full-rate native poses and raw camera feeds.
        # The display uses the optimized ground clouds, model TF and one JPEG stream.
        display_topics='["^/(?:tf|tf_static|camera/(?:image|display)/compressed|go2_visual/(?:ground/(?:scan|dense_map|reference)|live/(?:model_mesh|surface)|detail/local)|localization/(?:valid|status)|operator/status|control/enable|navigation/cancel)$"]'
    elif [[ $mode == native ]]; then
        # Only expose final display clouds; the internal registered scan duplicates the right pane.
        display_topics=$(/usr/bin/python3 -c 'import json,sys; print(json.dumps(["^(?!/go2_native/(?:registered_scan|path|lidar_pose|mount_dds|mount_ros1_11311)$)" + v.lstrip("^") for v in json.loads(sys.argv[1])]))' "$display_topics")
    fi
    for option in "topic_whitelist:=$display_topics" \
                  send_buffer_limit:=25165824; do
        if roslaunch -p 11321 --dump-params foxglove_bridge foxglove_bridge.launch \
                "${bridge_args[@]}" "$option" >"$run_dir/D_bridge_params.yaml" 2>"$run_dir/D_bridge_options.log"; then
            bridge_args+=("$option")
        else
            echo "当前 bridge launch 未接受 $option，请查看 $run_dir/D_bridge_options.log。" >&2
            exit 1
        fi
    done
    start D_bridge roslaunch -p 11321 foxglove_bridge foxglove_bridge.launch "${bridge_args[@]}"
else
    echo '复用现有 Foxglove bridge 8766。'
fi
/usr/bin/python3 "$here/foxglove_endpoint.py" || { tail -n 12 "$run_dir/D_bridge.log" 2>/dev/null || true; exit 1; }
echo "建图和导航共用 Foxglove 布局 $(dirname "$here")/Go2.json"
start D_map_frame /usr/bin/python3 -u "$here/display_map_frame.py" "_mapping_mode:=$mode"
if [[ $mode == go2 ]]; then
    camera_tmp=$(mktemp -d /dev/shm/go2_d435_XXXXXX)
    export GO2_CAMERA_DIR="$camera_tmp"
fi
if [[ $mode == native || $mode == go2 ]]; then
    if [[ ${GO2_NATIVE_SOURCE:-auto} != ros1 ]] && command -v docker >/dev/null && ! docker info >/dev/null 2>&1; then
        if ! sudo -v; then
            if [[ ${GO2_NATIVE_SOURCE:-auto} == ros2 ]]; then exit 1; fi
            echo "无法获得 Docker 权限，继续等待 ROS1 本体来源。" >&2
        fi
    fi
    start B_native /bin/bash "$here/native_odom.sh"
fi
if [[ $mode == native ]]; then
    start G_model /usr/bin/python3 -u "$here/native_model.py"
    start A_lidar roslaunch -p 11321 livox_ros_driver2 msg_MID360s.launch
    start A_front_filter /usr/bin/python3 -u "$here/mapping_front_filter.py" _uses_lio:=false
    wait_topic /go2_mapping/lidar_front/point_num
    start C_native_cloud /usr/bin/python3 -u "$here/native_cloud.py" \
        /livox/lidar:=/go2_mapping/lidar_front
    start F_dense /usr/bin/python3 -u "$here/dense_map.py" \
        /lio_sam/mapping/cloud_registered_raw:=/go2_native/registered_scan \
        /lio_sam/mapping/path:=/go2_native/path "_archive_dir:=$run_dir/dense" \
        _surveyed_corridor:=true _corridor_pose_topic:=/go2_native/lidar_pose \
        _corridor_motion_topic:=/go2_native/lidar_pose \
        _voxel:=0.015 _fine_voxel:=0.0075 _max_points:=450000 _scan_period:=0.09 _period:=3.5
    echo '原生里程计模式。请在平地站稳后开始。模型等 Go2 本体位姿，点云等机身到雷达的标定和同时段的位姿。'
    # Follow by descriptor; each child owns its log for this run.
    tail -n +1 -q -f "$run_dir"/{B_native,A_front_filter,C_native_cloud,G_model,F_dense}.log &
    status_tail=$!
    while :; do sleep 2; check_alive; done
fi
if [[ $mode == go2 ]]; then
    start K_status /usr/bin/python3 -u "$here/mapping_status.py"
    start J_camera /usr/bin/python3 -u "$here/d435_camera.py"
    start C_native_seed /usr/bin/python3 -u "$here/native_lio_seed.py"
    tail -n +1 -q -f "$run_dir"/{B_native,C_native_seed,J_camera}.log &
    status_tail=$!
fi
start A_lidar roslaunch -p 11321 livox_ros_driver2 msg_MID360s.launch
wait_topic /livox/lidar/point_num
wait_topic /livox/imu/header

cat >"$run_dir/imu_units.py" <<'PY'
import rospy
from sensor_msgs.msg import Imu

GRAVITY = 9.8035
rospy.init_node("mid360s_imu_units")
publisher = rospy.Publisher("/mid360s/imu_si", Imu, queue_size=200)

def receive(message):
    message.linear_acceleration.x *= GRAVITY
    message.linear_acceleration.y *= GRAVITY
    message.linear_acceleration.z *= GRAVITY
    if message.linear_acceleration_covariance[0] >= 0:
        message.linear_acceleration_covariance = [
            value * GRAVITY * GRAVITY for value in message.linear_acceleration_covariance
        ]
    publisher.publish(message)

subscriber = rospy.Subscriber("/livox/imu", Imu, receive, queue_size=200, tcp_nodelay=True)
rospy.spin()
PY
start B_imu_units /usr/bin/python3 -u "$run_dir/imu_units.py"
start B_attitude rosrun imu_filter_madgwick imu_filter_node __name:=mid360s_attitude \
    _use_mag:=false _world_frame:=enu _publish_tf:=false _remove_gravity_vector:=false \
    imu/data_raw:=/mid360s/imu_si imu/data:=/mid360s/imu_filtered
wait_topic /mid360s/imu_filtered/header

rosparam load "$lio_share/config/paramsLivoxIMU.yaml"
# One mapping-only input for every map and both LIO launch paths. The driver
# remains 360 degrees for diagnostics and the separate navigation process.
rosparam set /lio_sam/pointCloudTopic /go2_mapping/lidar_front
rosparam set /lio_sam/imuTopic /mid360s/imu_filtered
rosparam set /lio_sam/imuType 1
# Disable supplemental synthesized-attitude correction in incremental odometry.
rosparam set /lio_sam/imuRPYWeight 0.0
rosparam set /lio_sam/extrinsicRPY '[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]'
rosparam set /lio_sam/useImuHeadingInitialization false
rosparam set /lio_sam/savePCD false
start A_front_filter /usr/bin/python3 -u "$here/mapping_front_filter.py"
wait_topic /go2_mapping/lidar_front/point_num
show_progress
echo '所有新建地图仅写入机身前方回波（base_link X>=0），后方回波不参与配准、回环和地图保存。'
if [[ $mode == go2 ]]; then
    rosparam set /lio_sam/odomTopic /go2_lio/unused_projection_odom
    rosparam set /lio_sam/loopClosureEnableFlag true
    rosparam set /lio_sam/useImuHeadingInitialization true
    echo 'Go2 本体里程计提供运动初值；MID-360S IMU 用于扫描去畸变；LIO-SAM 执行配准和回环。'
    start C_mapping roslaunch -p 11321 "$here/go2_lio_nodes.launch"
else
    start C_mapping roslaunch -p 11321 lio_sam module_loam.launch
fi
wait_topic /lio_sam/mapping/odometry/header

start E_obstacles /usr/bin/python3 -u "$here/mapping_obstacles.py"
start E_ground /bin/bash "$HOME/go2_farm_ground/start_ground.sh" --height 0.50 \
    /go2_visual/ground/scan:=/go2_visual/ground_full/scan \
    /go2_visual/ground/dense_map:=/go2_visual/ground_full/dense_map
motion_pose=/go2_lio/native_lidar_pose
if [[ $mode == lio ]]; then motion_pose=/lio_sam/mapping/odometry; fi
start F_dense /usr/bin/python3 -u "$here/dense_map.py" \
    _surveyed_corridor:=true _defer_corridor_filter:=true _corridor_pose_topic:=/lio_sam/mapping/odometry \
    "_corridor_motion_topic:=$motion_pose" \
    "_archive_dir:=$run_dir/dense" _voxel:=0.015 _fine_voxel:=0.0075 _max_points:=450000 _scan_period:=0.09 _period:=3.5
echo '新建图启用人工确认通行带：前进时清理机身前方 0～1m、左右各 0.5m 的全部高度点云；保存时清理历史点并记录可通行格。'
if [[ $mode == go2 ]]; then
    start G_model /usr/bin/python3 -u "$here/native_model.py" _lio_map:=true
else
    start G_model /usr/bin/python3 -u "$here/model_tf.py"
fi
start H_detail /bin/bash "$here/live_detail.sh"
if [[ $mode == lio ]]; then start I_motion /usr/bin/python3 -u "$here/motion_watch.py"; fi
echo "已启动。保持机器狗在平整地面静止，等待本窗口提示“地面已锁定”。"
echo 'Foxglove 连接端口 8766。保留本窗口，Ctrl+C 停止本次进程并保留归档。'
while :; do sleep 2; check_alive; show_progress; done
