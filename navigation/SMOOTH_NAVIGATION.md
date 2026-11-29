# Go2 连续导航优化（2026-11-29）

基于 `noetic-mid360s-detail` 的 `c992782cb37a6bf0bbaedac378d3872ebd215c30`，
分析同日约 16:59–17:00（北京时间）的现场日志。修改公共代码，对全部所选地图生效。

## 日志能确认什么

最直接的证据是：上游持续输出速度，但最终运动桥因 `corridor_pose_stale` 拒绝指令并发送 `StopMove`。
“位姿过期”与“足迹真的越出道路”是两个不同原因，本段记录的走廊拒绝计数全部标为前者。

从诊断时刻 16:59:56.961 到 17:00:17.006，约 20.045 秒内：

| 累计计数 | 起点 | 终点 | 本段增量 |
| --- | ---: | ---: | ---: |
| 收到速度 `cmd_received` | 9113 | 9512 | 399 |
| 接受速度 `cmd_gate_accepted` | 4437 | 4597 | 160 |
| 走廊拒绝 `cmd_dropped.corridor_boundary` | 4639 | 4878 | 239 |
| 停止请求 `Stop_requests` | 1501 | 1554 | 53 |

此间 `motion_disabled`、`localization_invalid_or_stale`、`odometry_or_cloud_stale`
的丢弃计数没有增长。走廊判定有指令回调和定时复查两个入口，其检查次数不能当作独立指令数。
53 次是停止请求数量，不等于已经测得 53 次完整的物理停走。

17:00:12.982 的滚动 20 秒窗口记录了 400 条 `/cmd_vel`，全部向前且非零，
平均 X 速度指令约 0.2998 m/s；里程计累计移动约 1.772 m。
走廊位姿年龄反复落在 0.60–0.75 秒附近，超过现有 0.6 秒限制；与此同时本体里程计输入可以只有几十毫秒。
这支持优先排查 TF 接收/发布延迟，不支持仅凭速度上限判断宇树步态异常。

本段 30 次 `Passing new path to controller` 的相邻间隔中位数约 1.2 秒。
它证明有周期性路径替换，不能单独证明路径形状大幅改变或者每次重规划都会停车。

日志还存在独立的 GICP 静止跳变拒绝（如 0.424 m、0.659 m 超过 0.35 m 限制），
以及 `waiting_for_timestamped_map_tf`、`scan_expired_during_ground_fit`。
真实定位失效仍需停止和恢复，不能用提高速度或续发旧指令掩盖。

## 对三个提议的处理

| 提议 | 判断与修改 |
| --- | --- |
| 0.3 改为 0.4 m/s | 已统一 DWB 上限/前进候选、平滑器和最终运动桥为 0.40；保留 0.40 m/s² 加减速，连续请求时约 1 秒升到上限；不会把低速或零指令强抬成 0.4。 |
| 不要等一次 GICP 才走一下 | 原实现已有基于里程计的有界定位保持和独立 20 Hz 下发；本次保留它们，重点减少末端检查占用和 TF 接收排队。 |
| 减少频繁改路径 | 单点和多点 BT 的周期重规划从 1.0 降到 0.5 Hz；跟随控制仍为 10 Hz，平滑/下发仍为 20 Hz。重新规划最早在下一周期处理，局部碰撞检查持续执行。 |

宇树官方 `go2_sport_client.cpp` 示例本身使用 `Move(0.3, 0, 0.3)`。
这说明 0.3 不是该示例排除的速度，但不保证任意固件、负载和地面上的步态品质。
0.4 是本轮要求的试验速度，不是已证实的厂家临界值。

## 具体实现

- 运动桥改用两个执行线程。TF listener 的独立回调组可接收变换，默认互斥组继续串行处理速度、有效性、传感器和下发定时器，避免停止和运动指令并发竞态。
- 运动桥的 `/cmd_vel`、仅用于新鲜度判断的 `/odom` 和 `/point_cloud2` 订阅只保留最新一个样本，减少排队后补发旧运动意图。定位器和地面处理的扫描历史不受影响。
- 走廊检查先验证真实位姿的新鲜度，再检查包含完整扫掠和原有插值包络的包围区域。如果该区域的每个栅格都允许通行，可以直接通过；否则回到原来的逐段多边形检查。未知格、禁行岛、外部边界和新 mask 仍生效，结果不缓存。
- 新增 `control_timing`，同时写入状态和结构化诊断，避免长文本截断后丢失。记录三个 TF 边的年龄、最近检查位姿年龄、检查耗时、定时器间隔及启动以来的最大值。
- 保留原始 TF 时间戳、0.6 秒走廊位姿期限、定位有效性、里程计/点云期限和指令超时。没有修改 GICP 接受门限、恢复授权或道路宽度。

目前日志不能区分“TF 发布者慢”和“运动桥订阅排队”各占多少。
此次改动消除已识别的串行处理与重复栅格计算开销；新的逐边时间证据用于继续定位残余延迟。
没有通过重置旧 TF 时间戳或放宽有效期来制造连续行走。

## 验证及限制

- 导航测试入口：`python3 -m unittest discover -s navigation/tests`。本轮共 284 项：280 项通过，4 项因缺少 Open3D 跳过。
- 新增生产回调测试：10 Hz 输入在 20 Hz 下发定时器上连续运行 6 秒，共 120 次 Move；不需要新的 GICP 匹配回调触发每次运动。使用真实门控方法和替代 ROS I/O，未测试 DDS 调度。
- 两个不同原点/形状的地图，500 组随机位姿和速度，将快速路径与原多边形精确扫掠逐项对比；包括禁行岛和 mask 更新。
- 验证过期 TF、定位无效、有效性心跳过期、点云过期、指令超时停车；恢复后必须收到新指令；低速与零速不被放大。
- 当前 x86 测试机器的开阔道路微基准：0.4 m/s、0.08 rad/s，200 次检查。原精确路径中位数约 1.894 ms，快速路径约 0.053 ms。此结果不是 Jetson 的耗时或实机行走提速比例，贴边时仍走精确路径。
- 工作环境未安装 ROS2/Open3D，相关 Open3D 测试明确跳过；已有 C++ 接口夹具测试不等于真实 ROS 链接/调度验证。机器狗步态、实际到点误差和连续性需要现场复测。

## 更新与复测

结束旧导航窗口后，在机器狗端执行：

```bash
git -C ~/go2-detail pull --ff-only origin noetic-mid360s-detail
bash ~/go2-detail/navigation/start.sh 地图名
```

沿用原来的地图名和任务启用方式，不需要重新建图。
每次启动会重新生成公共运动配置。先在同一段直路和缓弯上复测，再跑原来的多点路线。

关注新的 `/control/status` 和周期性 `Navigation control diagnostics`：

| 指标 | 如何判断 |
| --- | --- |
| `max_linear_speed=0.40` | 证明本轮确实加载了新上限。 |
| `control_timing.tick_gap_s` | 稳定巡航应接近 0.05 s；持续偏大意味着下发仍受调度影响。 |
| `control_timing.tf_edge_ages_s` | 分别查看 `map->odom`、`odom->base_link`、`base_link->base_footprint`，定位哪段先变旧；这些是依次采样的诊断值，不是同一时刻的同步测量。 |
| `corridor_pose_stale` 与 `Stop_requests` 的增量 | 在定位有效、道路足够宽的巡航区间，应不再像旧日志那样持续快速增长；正常到点、取消和真实故障产生停止请求是合理的。 |
| `corridor_current_footprint_outside` / `corridor_predicted_boundary` | 若出现，属于实际几何检查拒绝，需要看路径与道路位置，不能归为 TF 超时。 |
| GICP/地面状态 | 若 map 相关 TF 仍老或地面点云仍过期，继续排查发布端和处理调度，不直接放宽超时。 |

## 官方依据

- [Unitree Go2 运动示例](https://github.com/unitreerobotics/unitree_sdk2/blob/main/example/go2/go2_sport_client.cpp)：0.3 m/s 示例及周期运动调用。
- [Nav2 Humble Velocity Smoother](https://api.nav2.org/nav2-humble/html/md_nav2_velocity_smoother_README.html)：独立定时器、OPEN_LOOP、加减速约束和指令超时。
- [ROS REP-105](https://github.com/ros-infrastructure/rep/blob/master/rep-0105.rst)：连续局部里程计与全局地图修正的职责。
- [ROS2 Humble TransformListener](https://github.com/ros2/geometry2/blob/humble/tf2_ros_py/tf2_ros/transform_listener.py)：TF listener 使用独立 ReentrantCallbackGroup；单线程 executor 仍串行调度，故运动桥增加第二个执行线程。
