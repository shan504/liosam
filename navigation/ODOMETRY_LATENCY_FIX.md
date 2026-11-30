# 2026-11-30：定位反复失效、机器狗不前进

## 本次日志能确认的事实

附件 `粘贴的文本 (1)(1).txt` 的运行片段为北京时间 10:40:05.517–10:40:30.330，约 24.8 秒，随后用户按 Ctrl-C 结束。

- 87 条定位状态中，43 条 `tracking`、14 条 `odometry_hold`、30 条 `odometry_timeout`。
- 超时条目的 `odom_age` 为 0.60–0.68 秒，中位数约 0.625 秒，反复越过原有 0.6 秒门限；`last_match_failure=none`。
- 点云接收数增加 250，完成时间对齐数增加 247，TF 等待次数增加 2466；点云过期、无效 TF、时间拒绝、重复和队列丢弃计数均为 0。
- 有效状态到下一次失效的 30 个区间中，23 个不足 1 秒。频繁失效足以打断稳定定位及恢复过程，但本片段没有路线/权限状态，不能据此断言哪一个恢复条件正在等待。
- 第 98 行曾恢复到 `odom_age=0.06s`、`pending=0`，随后又变慢。这种追平后再积压的表现支持排查回调调度，而非直接修改时钟偏移。
- 片段没有 `u_turn_blocked`、`u_turn_prediction_blocked` 或速度命令记录，不能把这次不走直接认定为禁止掉头误拦截。第 94 行 Foxglove outbox full 是负载线索，不能独立证明根因。

这次重复出现的是上一份日志后半段的里程计/TF 时效问题。提高速度、继续放宽定位有效期或给旧位姿重新打时间戳，都不能解决数据晚到。

## 实际输入链路与代码缺陷

MID-360S 导航的里程计来源是 `/utlidar/robot_odom → nav_sensors.py → /odom + odom→base_link TF → Mapper`。旧 DDS bridge 的传感器转发不参与这条实际链路。

`nav_sensors.py` 在接收里程计时先发布其 TF 和 `/odom`，并拒绝年龄大于 0.35 秒的样本。发布点云前又要求里程计历史覆盖扫描结束时间。因此 Mapper 已收到某时刻的点云、其 TF 缓存却还早于扫描时间，说明该扫描需要的源里程计已经产生，存在下游交付/处理滞后；不是证明雷达本身没有对应里程计。

Mapper 已有三个执行线程，扫描 TF 查询也没有阻塞式等待。继续加线程不能排除以下问题：

1. **原生计算占住 Python 解释器。** 官方 Open3D v0.14.1 的 `registration_generalized_icp` Python 绑定没有释放 GIL；法线估计、协方差估计、体素降采样等也有类似边界。同一进程中的其他 Python 回调会被暂停，即使 ROS executor 有三个线程。v0.18.0 的 GICP 绑定已增加释放 GIL。机器人实际安装版本没有出现在附件中；0.14 是项目明确兼容的版本，不能说已现场核实。
2. **里程计回调等待状态锁。** `/odom` 回调更新缓存后同步调用 TF 发布，旧实现会等待 Mapper 共享状态锁。需要立即处理的新里程计因此可能排在计算/提交工作后。

## 公共实现修正

- 正常定位的点云构建、法线/协方差预处理、局部目标缓存、粗细 GICP 和输出体素降采样移入持久 `spawn` 子进程；Mapper 主进程继续处理 ROS、里程计和 TF。
- 自动重定位的 Open3D 搜索同样移入独立子进程，避免正常匹配已隔离、恢复阶段却再次暂停 TF 接收。保留原有异步工作线程、最新待办、确认帧数、generation/serial 和恢复授权条件。
- 子进程只返回计算数据。实际源时间戳、接收时间、原始 2 秒结果期限、静止创新检查、状态提交和定位有效性判断仍由主进程掌握。正常匹配与输出处理共享同一个源数据剩余期限，不给第二次调用重新计时。
- 每个计算进程最多一个在途请求。超时、退出或 IPC 故障会回收进程并拒绝结果；下一次可重新创建。若重启完成时旧扫描已过期，只丢弃该扫描，保留已经预热的进程供下一帧使用，避免永远冷启动。
- 恢复使用原地图的只读 mmap 描述，避免为每个进程复制完整地图。旧格式内存地图保留兼容路径；不改变地图内容或定位质量门限。
- TF 发布尝试非阻塞获取状态锁：锁忙就跳过这一轮发布，由原有 50 Hz 定时器重试；里程计缓存接收不等待该锁。发布时仍使用实际测量时间，不伪造新鲜度。
- 启动日志记录实际 Open3D 版本、计算进程 PID 和目标缓存信息；定位状态增加 `odom_input_age_s`、`odom_callback_gap_s`、`odom_received`、`solver_pid` 和 `solver_elapsed_s`，供现场区分源数据年龄与回调排队。

保留 0.40 m/s、正常左右转弯、碰撞检查、0.6 秒里程计有效期、定位失效停车及原有恢复权限。建图计算路径和保存的地图数据不因本次定位隔离而改变。后来加入的额外转角限制已按最新要求取消，见 [正常转弯误停修复](NORMAL_TURN_FIX.md)。

## 验证边界与复测

本地没有 ROS2、Open3D 和机器狗。进程测试使用真实 `spawn` 和刻意持 GIL 的原生调用 `ctypes.PyDLL(...).usleep(...)`：验证计算期间父进程还能持续执行里程计心跳；普通 `time.sleep()` 会释放 GIL，不能验证这个故障机制。

本轮完整测试入口 `python3 -m unittest discover -s navigation/tests -v`：共 308 项，304 项通过，4 项因没有 Open3D 跳过；`git diff --check` 通过。新增回归覆盖子进程退出、超时、迟到结果、并发关闭、忙时不积压任务、重建后丢旧扫描而保留预热缓存，以及主进程的源期限/generation 校验、恢复确认规则、两地图缓存入口、跨线程锁竞争和原时间戳发布。

实际执行了进程与 IPC 测试；定位后端方法通过窄接口替代测试验证分支与参数，不等于真实 Open3D 数值求解或 ROS/DDS 调度验证。

结束旧导航后更新并启动原地图：

```bash
git -C ~/go2-detail pull --ff-only origin noetic-mid360s-detail
bash ~/go2-detail/navigation/start.sh 地图名
```

不需要重新建图。启动应出现 `Isolated localization worker ready`，并显示子进程 PID/Open3D 版本。复测重点是 `odom_age` 不再反复越过 0.6 秒、点云 `pending` 不持续堆积、定位有效状态保持稳定，然后按原来的授权方式开始巡航。离线测试不代表已经消除现场所有网络、CPU 或传感器延迟。

## 官方源码依据

- [Open3D v0.14.1 registration 绑定](https://github.com/isl-org/Open3D/blob/v0.14.1/cpp/pybind/pipelines/registration/registration.cpp)：GICP 与其他 ICP 的 GIL 处理存在区别。
- [Open3D v0.18.0 registration 绑定](https://github.com/isl-org/Open3D/blob/v0.18.0/cpp/pybind/pipelines/registration/registration.cpp)：新版 GICP 已有 `gil_scoped_release`。
- [Open3D v0.14.1 点云绑定](https://github.com/isl-org/Open3D/blob/v0.14.1/cpp/pybind/geometry/pointcloud.cpp)：法线、协方差和体素处理仍需一起考虑，不能只隔离一个 GICP 函数。
