"""Run the existing navigation stack in a transient system-level service.

The privileged supervisor owns Docker/network setup. Preserve the requesting
user's HOME and map/cache ownership; no sudo ticket or interactive terminal is
needed after service startup. This module never enables motion or loads routes.
"""
import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import pwd
import re
import subprocess
import sys
from uuid import uuid4

from select_map import select


ROOT = Path(__file__).resolve().parents[1]
LABEL = 'go2.navigation.service_session'


@dataclass(frozen=True)
class Owner:
    uid: int
    gid: int
    name: str
    home: Path


def requesting_owner():
    uid = int(os.environ['SUDO_UID']) if os.geteuid() == 0 and 'SUDO_UID' in os.environ else os.getuid()
    account = pwd.getpwuid(uid)
    home = Path(account.pw_dir) if os.geteuid() == 0 and uid != 0 else Path.home()
    return Owner(uid, account.pw_gid, account.pw_name, home.resolve())


def privilege():
    return [] if os.geteuid() == 0 else ['sudo']


def unit_state(unit):
    result = subprocess.run(['systemctl', 'show', unit, '--no-pager',
                             '--property=LoadState,ActiveState,SubState,MainPID,Result,ExecMainStatus'],
                            text=True, capture_output=True, check=False, timeout=10)
    state = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
    if ((result.returncode != 0 and state.get('LoadState') != 'not-found') or
            'LoadState' not in state or 'ActiveState' not in state):
        raise RuntimeError('无法确认系统服务状态；未认定导航已停止：' + result.stderr.strip())
    return state


def active(state):
    return state.get('ActiveState') in ('active', 'activating', 'deactivating', 'reloading')


def service_directory(owner):
    return owner.home / '.local/state/go2-navigation/service'


def owned_directory(path, owner):
    missing = []
    current = path
    while not current.exists():
        missing.append(current)
        current = current.parent
    path.mkdir(parents=True, exist_ok=True)
    if os.geteuid() == 0:
        for entry in missing:
            os.chown(entry, owner.uid, owner.gid)


def prepare_user_files(owner):
    for path in (owner.home / '.ros', owner.home / '.cache/go2_lio_navigation/controller',
                 owner.home / '.local/state/go2-navigation/diagnostics', service_directory(owner)):
        owned_directory(path, owner)
    for path in (owner.home / '.ros/go2_lio_navigation.lock',
                 owner.home / '.ros/go2_one_command_start.lock',
                 service_directory(owner) / 'command.lock'):
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o660)
        except FileExistsError:
            continue
        with os.fdopen(descriptor, 'w'):
            if os.geteuid() == 0:
                os.chown(path, owner.uid, owner.gid)


def save_record(owner, record):
    target = service_directory(owner) / 'session.json'
    temporary = target.with_suffix('.pending')
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    if os.geteuid() == 0:
        os.chown(temporary, owner.uid, owner.gid)
    os.replace(temporary, target)


def load_record(owner):
    path = service_directory(owner) / 'session.json'
    if not path.is_file():
        return None
    value = json.loads(path.read_text())
    if (not isinstance(value, dict) or not isinstance(value.get('token'), str) or
            not isinstance(value.get('log'), str) or
            not re.fullmatch(r'[a-f0-9]{32}', value['token']) or
            value.get('unit') != f'go2-navigation-{owner.uid}-{value["token"]}.service' or
            Path(value.get('log', '')).parent != service_directory(owner) / value['token']):
        raise ValueError('后台导航记录无效；未发送任何停止指令')
    return value


def systemd_quote(value):
    # The transient D-Bus setter parses quoting, not unit-file specifiers.
    # Keep '%' literal: systemd escapes it when persisting the unit itself.
    # Exec arguments still undergo environment expansion at execution time.
    value = str(value).replace('$', '$$').replace('\\', '\\\\').replace('"', '\\"')
    return '"' + value.replace('\n', '\\n').replace('\r', '\\r').replace('\t', '\\t') + '"'


def start_command(owner, record, dds_file):
    log = record['log']
    cleanup = ' '.join(systemd_quote(value) for value in
                       ('/usr/bin/python3', '-B', ROOT / 'navigation/navigation_service.py',
                        '_cleanup', record['token']))
    command = privilege() + ['systemd-run', '--quiet', '--unit=' + record['unit'],
        '--description=Go2 local navigation', '--service-type=exec',
        '--property=User=root', '--property=Group=' + str(owner.gid),
        '--property=UMask=0002', '--property=Restart=no', '--property=KillMode=mixed',
        '--property=TimeoutStopSec=40s', '--property=StandardInput=null',
        '--property=StandardOutput=append:' + log,
        '--property=StandardError=append:' + log,
        '--property=ExecStopPost=' + cleanup]
    environment = dict(HOME=str(owner.home), USER=owner.name, LOGNAME=owner.name,
        GO2_NAV_OWNER_UID=str(owner.uid), GO2_NAV_OWNER_GID=str(owner.gid),
        GO2_DIAGNOSTICS_UID=str(owner.uid), GO2_DIAGNOSTICS_GID=str(owner.gid),
        GO2_NAV_SERVICE_SESSION=record['token'], GO2_DDS_FILE=str(dds_file),
        ROS_HOME=str(Path(record['log']).parent / 'ros'),
        ROS_LOG_DIR=str(Path(record['log']).parent / 'ros/log'),
        PYTHONDONTWRITEBYTECODE='1')
    command += ['--setenv=' + key + '=' + value for key, value in environment.items()]
    return command + ['/bin/bash', str(ROOT / 'navigation/start.sh').replace('$', '$$'),
                      record['map'].replace('$', '$$')]


def system_manager_available():
    return Path('/proc/1/comm').read_text().strip() == 'systemd'


def start(owner, argument):
    if not system_manager_available():
        raise RuntimeError('此后台模式需要机器人主机使用 systemd；请在机器人 Ubuntu 主机执行 service.sh。')
    version = select(argument, owner.home / 'go2_maps')
    dds_file = Path(os.environ.get('GO2_DDS_FILE', owner.home / 'cyclonedds_ws/cyclonedds.xml')).expanduser().resolve()
    if not dds_file.is_file():
        raise ValueError('缺少 Go2 DDS 配置：' + str(dds_file))
    prepare_user_files(owner)
    with (service_directory(owner) / 'command.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = load_record(owner)
        if previous is not None and active(unit_state(previous['unit'])):
            raise ValueError('后台导航仍在运行；先用 service.sh status 查看，需结束时执行 service.sh stop。')
        token = uuid4().hex
        directory = service_directory(owner) / token
        owned_directory(directory / 'ros', owner)
        log = directory / 'console.log'
        log.touch()
        if os.geteuid() == 0:
            os.chown(log, owner.uid, owner.gid)
        record = dict(unit=f'go2-navigation-{owner.uid}-{token}.service', token=token,
                      map=str(version), log=str(log), created_at=datetime.now(timezone.utc).isoformat())
        save_record(owner, record)
        result = subprocess.run(start_command(owner, record, dds_file), check=False)
        if result.returncode != 0:
            record['launch_error'] = result.returncode
            save_record(owner, record)
            raise RuntimeError('后台服务启动请求失败；请查看上方 systemd/sudo 输出。')
    print(f'后台导航启动请求已接受：{record["unit"]}\n地图：{version}\n'
          f'日志：{log}\n准备过程请看 service.sh logs --follow。SSH/Foxglove 断开不会撤销这个系统服务。\n'
          '运动仍默认关闭；定位就绪后用 routes.sh run 路线名显式启动已保存路线。')


def cleanup_container(token):
    if not re.fullmatch(r'[a-f0-9]{32}', token):
        raise ValueError('invalid service session token')
    result = subprocess.run(['docker', 'ps', '-aq', '--filter', f'label={LABEL}={token}'], text=True,
                            capture_output=True, check=False, timeout=10)
    if result.returncode:
        raise RuntimeError('无法查询本次导航容器，不能确认清理完成：' + result.stderr.strip())
    for container_id in result.stdout.split():
        # IDs cannot be reused by a newer session; verify the label as well.
        inspection = subprocess.run(['docker', 'inspect', container_id], text=True,
                                    capture_output=True, check=False, timeout=10)
        if inspection.returncode:
            continue  # --rm may already have removed it between ps and inspect.
        entries = json.loads(inspection.stdout)
        if len(entries) != 1 or (entries[0].get('Config', {}).get('Labels') or {}).get(LABEL) != token:
            continue
        # This includes the temporary map preparation container. ExecStopPost
        # also runs after forced supervisor termination or a startup failure.
        stopped = subprocess.run(['docker', 'stop', '--time', '5', container_id],
                                 text=True, capture_output=True, check=False, timeout=15)
        if stopped.returncode:
            remaining = subprocess.run(['docker', 'inspect', container_id], text=True,
                                       capture_output=True, check=False, timeout=10)
            if remaining.returncode == 0 and any(entry.get('State', {}).get('Running')
                                               for entry in json.loads(remaining.stdout)):
                raise RuntimeError('本次导航容器仍在运行：' + container_id)
    # An inspect failure alone cannot distinguish --rm from a daemon outage.
    remaining = subprocess.run(['docker', 'ps', '-q', '--filter', f'label={LABEL}={token}'],
                               text=True, capture_output=True, check=False, timeout=10)
    if remaining.returncode or remaining.stdout.strip():
        raise RuntimeError('无法确认本次导航容器已全部停止：' + remaining.stderr.strip())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('start', help='后台准备指定地图；不启用运动').add_argument('map')
    commands.add_parser('status', help='查看本机系统服务状态')
    logs = commands.add_parser('logs', help='查看本机日志，不依赖 Foxglove')
    logs.add_argument('--follow', '-f', action='store_true')
    commands.add_parser('stop', help='停止本后台会话和导航，不删除路线文件')
    commands.add_parser('_cleanup', help=argparse.SUPPRESS).add_argument('token')
    args = parser.parse_args(argv)
    try:
        if args.command == '_cleanup':
            cleanup_container(args.token)
            return 0
        owner = requesting_owner()
        if args.command == 'start':
            start(owner, args.map)
            return 0
        record = load_record(owner)
        if record is None:
            print('没有后台导航会话记录。')
            return 0
        if args.command == 'logs':
            return subprocess.run(['tail', '-n', '80'] + (['-F'] if args.follow else []) +
                                  ['--', record['log']], check=False).returncode
        if args.command == 'stop':
            state = unit_state(record['unit'])
            if active(state):
                subprocess.run(privilege() + ['systemctl', 'stop', record['unit']], check=True)
            if active(unit_state(record['unit'])):
                raise RuntimeError('停止请求已发送，但服务仍在运行；请检查 service.sh status 和日志。')
            # Also retry cleanup after a failed service/ExecStopPost. It is
            # restricted to this token and needs no saved sudo credentials.
            subprocess.run(privilege() + ['/usr/bin/python3', '-B', str(Path(__file__).resolve()),
                                          '_cleanup', record['token']], check=True)
            print(f'本次后台导航已停止：{record["unit"]}；路线文件保留，重新启动不会自动启用运动。')
            return 0
        state = unit_state(record['unit'])
        print(f'地图：{record["map"]}\n服务：{record["unit"]}\n'
              f'状态：{state.get("ActiveState", "unknown")}/{state.get("SubState", "unknown")}；'
              f'主进程：{state.get("MainPID", "0")}；结果：{state.get("Result", "unknown")}\n'
              f'日志：{record["log"]}\n此状态表示服务运行状态；定位/路线执行情况请另看 routes.sh check 和日志。')
        return 0
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
