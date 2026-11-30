"""Subprocess boundaries for lifecycle tests; no ROS, Docker or systemd daemon.

The systemd stub only simulates its detached process boundary. The repository's
real start.sh and run_stack.py perform startup, lease revocation and stop order.
"""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def event(name, **values):
    with open(os.environ['TEST_EVENTS'], 'a') as output:
        output.write(json.dumps(dict(name=name, pid=os.getpid(), **values)) + '\n')


def wait_for_signal(role):
    def stop(signum, frame):
        event(role + '-stop', signal=signum)
        sys.exit(0)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    event(role + '-ready')
    while True:
        signal.pause()


def main():
    role, args = sys.argv[1], sys.argv[2:]
    if role == 'cli':
        sys.path.insert(0, os.environ['TEST_NAV'])
        import navigation_service as service
        service.ROOT = Path(os.environ['TEST_REPO'])
        service.system_manager_available = lambda: True
        if service.main(['start', 'field_a']):
            return 1
        event('ssh-ready')
        while True:
            signal.pause()
    if role == 'systemd':
        env = os.environ.copy()
        for arg in args:
            if arg.startswith('--setenv='):
                key, value = arg[len('--setenv='):].split('=', 1)
                env[key] = value
        log_arg = next(arg for arg in args if arg.startswith('--property=StandardOutput=append:'))
        log_path = log_arg.split('append:', 1)[1]
        command = [value.replace('$$', '$') for value in args[args.index('/bin/bash'):]]
        with open(log_path, 'a') as output:
            child = subprocess.Popen(command, env=env, start_new_session=True,
                                     stdin=subprocess.DEVNULL, stdout=output, stderr=output)
        event('service-created', service_pid=child.pid)
        return 0
    if role == 'sudo':
        if args == ['-v']:
            return 0
        os.execvp(args[0], args)
    if role == 'ip':
        return 0
    if role == 'lidar':
        (Path(args[0]) / 'scan.bin').write_bytes(b'scan')
        wait_for_signal('lidar')
    if role == 'docker':
        if args[0] != 'run':
            return 0
        mounts = dict(arg.split(':', 2)[:2][::-1] for index, arg in enumerate(args)
                      if index and args[index - 1] == '-v')
        if args[args.index('--network') + 1] == 'none':
            name = 'original-go2-' + 'a' * 24
            target = Path(mounts['/cache']) / name
            target.mkdir(parents=True, exist_ok=True)
            for filename in ('map.pcd', 'metadata.yaml', 'nav.yaml', 'nav.pgm',
                             'corridor_keepout.yaml', 'corridor_keepout.pgm',
                             'corridor_core.yaml', 'corridor_core.pgm',
                             'corridor_preference.yaml', 'corridor_preference.pgm'):
                (target / filename).write_text('fixture')
            event('preparation', args=args)
            print('/cache/' + name)
            return 0
        event('container-ready', lease=str(Path(mounts['/run/go2_scan']) / 'running'), args=args)
        return subprocess.call([sys.executable, __file__, 'stack', mounts['/run/go2_scan']])
    if role == 'stack':
        sys.path.insert(0, os.environ['TEST_NAV'])
        import run_stack
        actual_popen = subprocess.Popen
        lease = Path(args[0]) / 'running'
        run_stack.Path = lambda value: lease if str(value) == '/run/go2_scan/running' else Path(value)

        def spawn(command, **kwargs):
            name = 'navigation' if command[0] == 'ros2' else (
                'sensors' if str(command[2]).endswith('nav_sensors.py') else 'model')
            return actual_popen([sys.executable, __file__, 'child', name], **kwargs)

        run_stack.subprocess.Popen = spawn
        event('stack-ready')
        return run_stack.run()
    if role == 'child':
        wait_for_signal(args[0])
    raise ValueError(role)


if __name__ == '__main__':
    sys.exit(main())
