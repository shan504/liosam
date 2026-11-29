"""Require physical-sensor XYZ before applying the measured body mount once.

Livox driver2 applies JSON extrinsic_parameter to CustomMsg XYZ. A second
body_from_lidar transform would therefore be wrong if both contain a mount.
Never rewrite an installed driver configuration or an archived calibration.
"""
import argparse
import json
import math
from pathlib import Path

FIELDS = ('roll', 'pitch', 'yaw', 'x', 'y', 'z')


def validate_driver_config(config, source='driver configuration'):
    rows = config.get('lidar_configs') if isinstance(config, dict) else None
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        raise ValueError('驱动坐标检查需要恰好一个 lidar_configs 配置')
    raw = rows[0].get('extrinsic_parameter', {})
    if not isinstance(raw, dict):
        raise ValueError('驱动 extrinsic_parameter 必须是对象')
    values = {}
    for key in FIELDS:
        value = raw.get(key, 0 if key in ('x', 'y', 'z') else 0.)
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
            raise ValueError('驱动外参字段无效：' + key)
        if key in ('x', 'y', 'z') and (not isinstance(value, int) or not -(2**31) <= value < 2**31):
            raise ValueError('驱动平移字段必须是 int32 毫米：' + key)
        values[key] = int(value) if key in ('x', 'y', 'z') else float(value)
    # Zero is exact in degrees or translation units; no unit inference or
    # silent inverse transform is needed to establish this coordinate contract.
    if any(abs(value) > 1e-12 for value in values.values()):
        raise ValueError('雷达驱动已配置非零 extrinsic_parameter：' + json.dumps(values) +
                         '。driver2 会先变换 CustomMsg，不能再叠加 base_link 安装外参；'
                         '已停止，未翻转坐标或修改标定。请核对驱动配置与建图时配置，'
                         '确认原始雷达 XYZ 后再启动：' + str(source))
    return dict(version=1, coordinate_contract='physical_lidar_xyz',
                driver_extrinsic=values, config_path=str(source),
                driver_rotation_unit='degrees', driver_translation_unit='millimetres',
                lidar_ip=str(rows[0].get('ip', '')), driver_transform_identity=True)


def read_contract(path):
    value = json.loads(Path(path).read_text())
    if (not isinstance(value, dict) or value.get('version') != 1 or
            value.get('coordinate_contract') != 'physical_lidar_xyz' or
            value.get('driver_transform_identity') is not True):
        raise ValueError('缺少本次驱动的物理雷达坐标确认，不能猜测前后方向')
    raw = value.get('driver_extrinsic')
    if not isinstance(raw, dict) or any(key not in raw for key in FIELDS):
        raise ValueError('本次驱动坐标确认缺少完整外参')
    checked = validate_driver_config(dict(lidar_configs=[dict(
        extrinsic_parameter=raw, ip=value.get('lidar_ip', ''))]), value.get('config_path', str(path)))
    return checked


def archive_contract(directory):
    """Check recorded contracts if present; legacy archives remain explicit unknown."""
    path = Path(directory) / 'live' / 'mapping_parameters.json'
    if not path.is_file():
        return dict(state='not_recorded')
    parameters = json.loads(path.read_text())
    contract = parameters.get('/go2_driver_geometry')
    if contract is None:
        return dict(state='not_recorded')
    if (not isinstance(contract, dict) or contract.get('version') != 1 or
            contract.get('driver_transform_identity') is not True):
        raise ValueError('存档驱动坐标合同无效')
    checked = validate_driver_config(dict(lidar_configs=[dict(
        extrinsic_parameter=contract.get('driver_extrinsic'), ip=contract.get('lidar_ip', ''))]),
        contract.get('config_path', str(path)))
    if contract.get('coordinate_contract') != checked['coordinate_contract']:
        raise ValueError('存档驱动坐标合同与当前物理雷达 XYZ 不一致')
    return dict(state='identity_recorded', **checked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path, nargs='?')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--launch-config-path', action='store_true',
                        help='read roslaunch --dump-params YAML on stdin and print its actual driver config path')
    args = parser.parse_args()
    try:
        if args.launch_config_path:
            import sys
            import yaml
            parameters = yaml.safe_load(sys.stdin.read())
            if not isinstance(parameters, dict):
                raise ValueError('驱动 launch 参数不是 YAML 对象')
            candidates = [value for key, value in parameters.items()
                          if isinstance(key, str) and key.rstrip('/').endswith('/user_config_path')]
            if len(candidates) != 1 or not isinstance(candidates[0], str) or not Path(candidates[0]).is_file():
                raise ValueError('驱动 launch 必须提供唯一且可读的 user_config_path')
            print(candidates[0])
            return
        if args.config is None:
            parser.error('需要驱动 JSON 配置路径')
        contract = validate_driver_config(json.loads(args.config.read_text()), args.config)
    except (OSError, TypeError, ValueError, KeyError) as exc:
        raise SystemExit(str(exc))
    text = json.dumps(contract, ensure_ascii=False, allow_nan=False) + '\n'
    if args.output:
        pending = args.output.with_suffix('.pending')
        pending.write_text(text)
        pending.replace(args.output)
    else:
        print(text, end='')


if __name__ == '__main__':
    main()
