"""Real spawned-process regressions; no ROS/Open3D or synthetic sleep solver."""
import os
from pathlib import Path
import sys
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'original_go2/go2_3d'))
sys.path.insert(0, str(Path(__file__).parent / 'fixtures'))
from native_worker import SpawnWorker, WorkerError


class NativeWorkerTests(unittest.TestCase):
    def worker(self):
        value = SpawnWorker('native_worker_backend', 'Backend', startup_timeout=5.)
        self.addCleanup(value.close)
        return value

    def test_process_is_persistent_and_not_the_ros_process(self):
        worker = self.worker()
        first = worker.call('echo', 1)
        second = worker.call('echo', 2)
        self.assertNotEqual(first['pid'], os.getpid())
        self.assertEqual(first['pid'], second['pid'])
        self.assertEqual(second['value'], 2)
        self.assertEqual(worker.status()['backend_info']['fixture'], 'holds_child_gil')

    def test_native_gil_hold_does_not_freeze_parent_odometry_heartbeat(self):
        worker = self.worker()
        result = []
        thread = threading.Thread(target=lambda: result.append(
            worker.call('block_gil', 400_000, 'completed', timeout=2.)))
        thread.start()
        timestamps = []
        while thread.is_alive():
            # Stand-in for incoming measured odometry, not a synthetic old
            # pose whose timestamp is refreshed. Solver and callbacks must
            # be able to run concurrently even when native code holds its GIL.
            timestamps.append(time.monotonic_ns())
            thread.join(timeout=.01)
        self.assertEqual(result, ['completed'])
        self.assertGreaterEqual(len(timestamps), 8)
        self.assertGreater(timestamps[-1] - timestamps[0], 200_000_000)

    def test_timeout_discards_process_and_late_result_before_restart(self):
        worker = self.worker()
        first_pid = worker.status()['worker_pid']
        started = time.monotonic()
        with self.assertRaisesRegex(WorkerError, 'deadline'):
            worker.call('block_gil', 800_000, 'old-result', timeout=.08)
        self.assertLess(time.monotonic() - started, 1.5)
        self.assertFalse(worker.status()['alive'])
        result = worker.call('echo', 'new-result', timeout=3.)
        self.assertEqual(result['value'], 'new-result')
        self.assertNotEqual(result['pid'], first_pid)

    def test_crash_and_backend_error_never_become_accepted_results(self):
        worker = self.worker()
        with self.assertRaisesRegex(WorkerError, 'exited'):
            worker.call('crash', timeout=1.)
        self.assertEqual(worker.call('echo', 'after-crash', timeout=3.)['value'], 'after-crash')
        with self.assertRaisesRegex(WorkerError, 'deliberate backend failure'):
            worker.call('fail')

    def test_slow_restart_keeps_warmed_worker_but_does_not_send_expired_input(self):
        worker = SpawnWorker('native_worker_backend', 'Backend',
                             kwargs={'startup_delay_us': 150_000}, startup_timeout=5.)
        self.addCleanup(worker.close)
        with self.assertRaises(WorkerError):
            worker.call('crash', timeout=1.)
        with self.assertRaisesRegex(WorkerError, 'ready after'):
            worker.call('echo', 'expired', timeout=.02)
        self.assertTrue(worker.status()['alive'])
        pid = worker.status()['worker_pid']
        self.assertEqual(worker.call('echo', 'fresh')['value'], 'fresh')
        self.assertEqual(worker.status()['worker_pid'], pid)

    def test_reply_received_before_deadline_but_processed_late_is_rejected(self):
        worker = self.worker()
        wait = worker._wait
        def delayed_read(*args):
            reply = wait(*args)
            time.sleep(.08)  # Simulate descheduling after IPC receive.
            return reply
        worker._wait = delayed_read
        with self.assertRaisesRegex(WorkerError, 'after the call deadline'):
            worker.call('echo', 'late', timeout=.04)
        self.assertFalse(worker.status()['alive'])

    def test_close_interrupts_call_without_waiting_for_native_work(self):
        worker = self.worker()
        errors = []
        def request():
            try:
                worker.call('block_gil', 5_000_000, 'must-not-return', timeout=10.)
            except WorkerError as error:
                errors.append(str(error))
        thread = threading.Thread(target=request)
        thread.start()
        time.sleep(.05)
        started = time.monotonic()
        worker.close()
        thread.join(timeout=1.)
        self.assertFalse(thread.is_alive())
        self.assertTrue(errors)
        self.assertLess(time.monotonic() - started, 1.5)
        self.assertFalse(worker.status()['alive'])
        with self.assertRaises(WorkerError):
            worker.call('echo', 1)

    def test_second_call_cannot_build_a_backlog_behind_busy_solver(self):
        worker = self.worker()
        result = []
        thread = threading.Thread(target=lambda: result.append(
            worker.call('block_gil', 300_000, 'first')))
        thread.start()
        time.sleep(.04)
        with self.assertRaisesRegex(WorkerError, 'busy'):
            worker.call('echo', 'not-queued', timeout=.02)
        thread.join(timeout=2.)
        self.assertEqual(result, ['first'])
        self.assertEqual(worker.call('echo', 'latest')['value'], 'latest')


if __name__ == '__main__':
    unittest.main()
