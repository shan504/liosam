#!/usr/bin/env python3
"""Read live source-frame evidence; never controls the robot or edits a mount."""
import argparse
import json
import time


def summary(value):
    sectors = value.get('body_sectors', {})
    age = value.get('source_age_s')
    age_text = '未知' if age is None else '%.3f s' % age
    return (f"状态={value.get('state')}；扫描年龄={age_text}；"
            f"本帧自回波过滤={value.get('self_removed_points', '?')} 点；"
            f"机身 0.5–3 m 四方向：前(+X)={sectors.get('front', '?')}，"
            f"后(-X)={sectors.get('rear', '?')}，左(+Y)={sectors.get('left', '?')}，"
            f"右(-Y)={sectors.get('right', '?')}" +
            (f"；原因={value['reason']}" if value.get('reason') else ''))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=12.)
    args = parser.parse_args()
    if not 1. <= args.seconds <= 120.:
        parser.error('--seconds 必须为 1–120 秒')
    import rclpy
    from std_msgs.msg import String
    rclpy.init()
    node = rclpy.create_node('go2_read_sensor_geometry')
    received = []
    last_stamp = None

    def receive(msg):
        nonlocal last_stamp
        try:
            value = json.loads(msg.data)
            if not isinstance(value, dict):
                raise ValueError('需要 JSON 对象')
        except (TypeError, ValueError) as exc:
            print('诊断消息无效：' + str(exc), flush=True)
            return
        if not received:
            print('实际物理雷达帧：', value.get('physical_sensor_frame'))
            print('输出帧：', value.get('output_frame'))
            print('base_link <- 雷达 XYZ / XYZW：', value.get('body_from_lidar'))
            print('驱动外参：', json.dumps(value.get('driver'), ensure_ascii=False))
            print('建图时驱动外参：', json.dumps(value.get('archived_driver'), ensure_ascii=False))
            print('以下按机身坐标统计，地图朝向不会改变前后符号。计数包含周围物体，不能自动识别人。')
        received.append(value)
        stamp = value.get('source_stamp_ns')
        if stamp != last_stamp or value.get('state') != 'publishing_physical_scan':
            print(summary(value), flush=True)
            last_stamp = stamp

    subscription = node.create_subscription(String, '/navigation/sensor_status', receive, 1)
    print('只读检查，不发送运动。保持机器狗静止，人在前后移动时观察对应计数的变化。', flush=True)
    end = time.monotonic() + args.seconds
    try:
        while rclpy.ok() and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=.2)
        if not received:
            raise SystemExit('没有收到 /navigation/sensor_status；请更新后重启导航，再运行本命令。')
    finally:
        node.destroy_subscription(subscription)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
