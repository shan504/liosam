"""Service ownership, isolated cleanup and real supervisor signal regression."""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock


NAV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(NAV))
import navigation_service as service

FIXTURE = NAV / 'tests/fixtures/service_processes.py'


def result(stdout='', code=0, stderr=''):
    return subprocess.CompletedProcess([], code, stdout, stderr)


class ServiceTests(unittest.TestCase):
    def owner(self, home):
        return service.Owner(os.getuid(), os.getgid(), 'test-user', Path(home))

    def record(self, owner, token='a' * 32):
        return dict(token=token, unit=f'go2-navigation-{owner.uid}-{token}.service',
                    map='/maps/map with spaces/version',
                    log=str(service.service_directory(owner) / token / 'console.log'))

    def test_service_is_root_system_manager_with_original_user_files(self):
        owner = service.Owner(1234, 2345, 'robot', Path('/home/robot'))
        record = self.record(owner)
        with mock.patch.object(service, 'privilege', return_value=['sudo']):
            command = service.start_command(owner, record, '/home/robot/dds.xml')
        self.assertEqual(command[:2], ['sudo', 'systemd-run'])
        for value in ('--service-type=exec', '--property=User=root', '--property=Group=2345',
                      '--property=KillMode=mixed', '--property=Restart=no',
                      '--property=StandardInput=null', '--setenv=HOME=/home/robot',
                      '--setenv=GO2_NAV_OWNER_UID=1234', '--setenv=GO2_DIAGNOSTICS_UID=1234',
                      '--setenv=PYTHONDONTWRITEBYTECODE=1'):
            self.assertIn(value, command)
        self.assertTrue(any(arg.startswith('--setenv=ROS_HOME=/home/robot/.local/state/') for arg in command))
        self.assertTrue(any(arg.startswith('--property=ExecStopPost=') and record['token'] in arg for arg in command))
        self.assertFalse({'--user', '--scope', '--pty', '--pipe'} & set(command))
        self.assertEqual(command[-1], record['map'])
        self.assertNotIn('routes.sh', ' '.join(command))

    def test_only_new_user_files_are_reassigned_including_command_lock(self):
        with tempfile.TemporaryDirectory() as work:
            owner = self.owner(work)
            existing = Path(work) / '.ros'
            existing.mkdir()
            with mock.patch.object(service.os, 'geteuid', return_value=0), mock.patch.object(service.os, 'chown') as chown:
                service.prepare_user_files(owner)
                changed = {call.args[0] for call in chown.call_args_list}
                self.assertNotIn(existing, changed)
                self.assertNotIn(Path(work), changed)
                self.assertIn(service.service_directory(owner) / 'command.lock', changed)
                self.assertIn(existing / 'go2_lio_navigation.lock', changed)
                chown.reset_mock()
                service.prepare_user_files(owner)
                chown.assert_not_called()

    def test_transient_paths_preserve_percent_and_escape_exec_dollars_only(self):
        owner = service.Owner(1234, 2345, 'robot', Path('/home/robot %n $HOME'))
        record = self.record(owner)
        record['map'] = '/maps/field %i ${USER} with spaces/v1'
        repo = Path('/repo %i ${HOME} "quoted"')
        dds = '/config/DDS %n $HOME.xml'
        with mock.patch.object(service, 'ROOT', repo):
            command = service.start_command(owner, record, dds)
        self.assertEqual(command[-1], '/maps/field %i $${USER} with spaces/v1')
        self.assertEqual(command[-2], str(repo / 'navigation/start.sh').replace('$', '$$'))
        self.assertIn('--property=StandardOutput=append:' + record['log'], command)
        self.assertIn('--setenv=HOME=' + str(owner.home), command)
        self.assertIn('--setenv=GO2_DDS_FILE=' + dds, command)
        cleanup = next(value for value in command if value.startswith('--property=ExecStopPost='))
        self.assertIn('%i $${HOME}', cleanup)
        self.assertIn('\\"quoted\\"', cleanup)
        self.assertNotIn('%%', cleanup)

    def test_status_query_fails_closed_and_not_found_is_explicit(self):
        with mock.patch.object(service.subprocess, 'run', return_value=result(code=1, stderr='Bus unavailable')):
            with self.assertRaisesRegex(RuntimeError, '无法确认'):
                service.unit_state('unit.service')
        with mock.patch.object(service.subprocess, 'run', return_value=result('LoadState=not-found\nActiveState=inactive\n', code=1)):
            self.assertFalse(service.active(service.unit_state('unit.service')))

    def test_cleanup_stops_preparation_and_live_ids_only_for_own_token(self):
        token = 'b' * 32
        calls = []

        def run(command, **kwargs):
            calls.append(command)
            if command[1] == 'ps':
                return result('prepare-id\nlive-id\nforeign-id\nremoved-id\n' if '-aq' in command else '')
            if command[1] == 'inspect':
                if command[2] == 'removed-id':
                    return result(code=1)
                label = 'c' * 32 if command[2] == 'foreign-id' else token
                return result(json.dumps([{'Config': {'Labels': {service.LABEL: label}}}]))
            return result()

        with mock.patch.object(service.subprocess, 'run', side_effect=run):
            service.cleanup_container(token)
        self.assertIn(f'label={service.LABEL}={token}', calls[0])
        self.assertEqual([call[-1] for call in calls if call[1] == 'stop'], ['prepare-id', 'live-id'])

    def test_cleanup_refuses_to_report_success_if_docker_unavailable_or_still_running(self):
        token = 'b' * 32
        with mock.patch.object(service.subprocess, 'run', return_value=result(code=1)):
            with self.assertRaises(RuntimeError):
                service.cleanup_container(token)
        own = json.dumps([{'Config': {'Labels': {service.LABEL: token}}, 'State': {'Running': True}}])
        with mock.patch.object(service.subprocess, 'run', side_effect=[result('id'), result(own), result(code=1), result(own)]):
            with self.assertRaisesRegex(RuntimeError, '仍在运行'):
                service.cleanup_container(token)
        with mock.patch.object(service.subprocess, 'run', side_effect=[result('id'), result(code=1), result(code=1)]):
            with self.assertRaisesRegex(RuntimeError, '无法确认'):
                service.cleanup_container(token)

    def test_start_selects_two_maps_without_enabling_motion(self):
        for name in ('north_field', 'south_field'):
            with self.subTest(map=name), tempfile.TemporaryDirectory() as work:
                owner = self.owner(work)
                version = Path(work) / 'go2_maps' / name / 'v1'
                version.mkdir(parents=True)
                (version / 'manifest.json').write_text(json.dumps({'map_file': 'map.pcd'}))
                for filename in ('map.pcd', 'keyframes.csv', 'scans.csv'):
                    (version / filename).touch()
                dds = Path(work) / 'dds.xml'
                dds.write_text('<CycloneDDS/>')
                with mock.patch.dict(os.environ, GO2_DDS_FILE=str(dds)), \
                        mock.patch.object(service, 'system_manager_available', return_value=True), \
                        mock.patch.object(service.subprocess, 'run', return_value=result()) as run, \
                        contextlib.redirect_stdout(io.StringIO()):
                    service.start(owner, name)
                self.assertEqual(run.call_count, 1)
                self.assertEqual(run.call_args.args[0][-1], str(version))
                self.assertEqual(service.load_record(owner)['map'], str(version))

    def test_stop_checks_state_then_retries_only_own_container_cleanup(self):
        owner = self.owner('/tmp/test-owner')
        record = self.record(owner)
        states = [{'ActiveState': 'active'}, {'ActiveState': 'inactive'}]
        with mock.patch.object(service, 'requesting_owner', return_value=owner), \
                mock.patch.object(service, 'load_record', return_value=record), \
                mock.patch.object(service, 'unit_state', side_effect=states), \
                mock.patch.object(service, 'privilege', return_value=['sudo']), \
                mock.patch.object(service.subprocess, 'run', return_value=result()) as run, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(service.main(['stop']), 0)
        self.assertEqual(run.call_args_list[0].args[0], ['sudo', 'systemctl', 'stop', record['unit']])
        self.assertEqual(run.call_args_list[1].args[0][-2:], ['_cleanup', record['token']])
        with mock.patch.object(service, 'requesting_owner', return_value=owner), \
                mock.patch.object(service, 'load_record', return_value=record), \
                mock.patch.object(service, 'unit_state', side_effect=RuntimeError('unknown')), \
                mock.patch.object(service.subprocess, 'run') as run, \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(service.main(['stop']), 1)
            run.assert_not_called()

    def test_real_supervisors_survive_ssh_hup_and_revoke_lease_before_sensor_stop(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            repo = root / 'repo'
            nav = repo / 'navigation'
            original = nav / 'original_go2/go2_3d'
            original.mkdir(parents=True)
            shutil.copy(NAV / 'start.sh', nav / 'start.sh')
            shutil.copy(NAV / 'select_map.py', nav / 'select_map.py')
            (original / 'fault_store.py').write_text(
                "def create_session(root, metadata):\n    target = root / 'fixture-session'\n    target.mkdir()\n    return target\n")
            (nav / 'lidar_host.sh').write_text(f'exec {sys.executable} {FIXTURE} lidar "$@"\n')
            bins = root / 'bin'
            bins.mkdir()
            for command, role in [('systemd-run', 'systemd'), ('docker', 'docker'), ('sudo', 'sudo'), ('ip', 'ip')]:
                wrapper = bins / command
                wrapper.write_text(f'#!/bin/bash\nexec {sys.executable} {FIXTURE} {role} "$@"\n')
                wrapper.chmod(0o755)
            home = root / 'home'
            version = home / 'go2_maps/field_a/v1'
            version.mkdir(parents=True)
            (version / 'manifest.json').write_text('{"map_file":"map.pcd"}')
            for filename in ('map.pcd', 'scans.csv', 'keyframes.csv'):
                (version / filename).touch()
            dds = home / 'dds.xml'
            dds.write_text('<CycloneDDS/>')
            events_path = root / 'events.jsonl'
            env = dict(os.environ, HOME=str(home), PATH=str(bins) + ':' + os.environ['PATH'],
                       TEST_NAV=str(NAV), TEST_REPO=str(repo), TEST_EVENTS=str(events_path),
                       GO2_DDS_FILE=str(dds), PYTHONDONTWRITEBYTECODE='1')
            env.pop('SUDO_UID', None)
            launcher = subprocess.Popen([sys.executable, str(FIXTURE), 'cli'], env=env,
                                        start_new_session=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            service_pid = None

            def events():
                return [json.loads(line) for line in events_path.read_text().splitlines()] if events_path.exists() else []

            def wait_until(predicate):
                deadline = time.monotonic() + 10.
                while time.monotonic() < deadline:
                    current = events()
                    if predicate(current):
                        return current
                    time.sleep(.03)
                logs = list(home.glob('.local/state/go2-navigation/service/*/console.log'))
                self.fail('process timeout: ' + repr(events()) + '\n' + '\n'.join(log.read_text() for log in logs))

            try:
                current = wait_until(lambda value: {'navigation-ready', 'sensors-ready', 'model-ready', 'ssh-ready'} <= {entry['name'] for entry in value})
                service_pid = next(entry['service_pid'] for entry in current if entry['name'] == 'service-created')
                lease = Path(next(entry['lease'] for entry in current if entry['name'] == 'container-ready'))
                self.assertTrue(lease.is_file())
                self.assertNotEqual(os.getsid(launcher.pid), os.getsid(service_pid))
                os.killpg(launcher.pid, signal.SIGHUP)
                self.assertEqual(launcher.wait(timeout=5), -signal.SIGHUP)
                time.sleep(.25)
                os.kill(service_pid, 0)
                self.assertTrue(lease.is_file())
                self.assertFalse(any(entry['name'].endswith('-stop') for entry in events()))
                os.kill(service_pid, signal.SIGTERM)
                current = wait_until(lambda value: 'lidar-stop' in {entry['name'] for entry in value})
                self.assertFalse(lease.exists())
                names = [entry['name'] for entry in current]
                self.assertLess(names.index('navigation-stop'), names.index('sensors-stop'))
                self.assertLess(names.index('navigation-stop'), names.index('model-stop'))
                self.assertLess(names.index('sensors-stop'), names.index('lidar-stop'))
                wait_until(lambda value: not lease.parent.exists())
                for entry in current:
                    if entry['name'] in ('preparation', 'container-ready'):
                        self.assertIn('--label', entry['args'])
                        self.assertTrue(any(arg.startswith(service.LABEL + '=') for arg in entry['args']))
            finally:
                for entry in events():
                    pid = entry.get('service_pid', entry['pid'])
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(pid, signal.SIGTERM)
                if launcher.poll() is None:
                    launcher.kill()
                launcher.communicate(timeout=5)


if __name__ == '__main__':
    unittest.main()
