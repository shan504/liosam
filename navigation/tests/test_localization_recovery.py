"""Recovery IPC/session regressions; geometry acceptance rules are unchanged."""
from dataclasses import dataclass
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'original_go2/go2_3d'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent / 'fixtures'))
from localization_recovery import RecoveryJob, RecoveryWorker, RemoteRelocalizer, map_source
from native_worker import SpawnWorker
from recovery_backend import load_map_source


@dataclass(frozen=True)
class FixtureConfig:
    max_scan_age: float = 1.0
    confirmations: int = 3


def fixture_factory(module, name, *, args, kwargs):
    if (module, name) != ('recovery_backend', 'RecoveryBackend'):
        raise AssertionError('unexpected production dispatch endpoint')
    return SpawnWorker('recovery_worker_backend', name, args=args, kwargs=kwargs,
                       startup_timeout=5.)


def job(tag, generation=1, serial=1, received=None):
    return RecoveryJob(generation, serial, tag, np.eye(4), np.eye(4), np.eye(4),
                       123_000_000_000, time.monotonic() if received is None else received)


class RecoveryMapTransport(unittest.TestCase):
    def test_mmap_and_contiguous_view_reopen_exact_coordinates_read_only(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'points.npy'
            original = np.arange(900., dtype=np.float64).reshape(300, 3)
            np.save(path, original)
            mapped = np.load(path, mmap_mode='r')
            for points, expected in ((mapped, original), (np.asarray(mapped[7:107]), original[7:107])):
                source = map_source(points)
                self.assertEqual(source['kind'], 'mmap')
                self.assertNotIn('points', source)
                reopened = load_map_source(source)
                np.testing.assert_array_equal(reopened, expected)
                self.assertFalse(reopened.flags.writeable)
                del reopened
            source = map_source(mapped)
            np.save(path, original + 1.)
            with self.assertRaisesRegex(ValueError, 'cache changed'):
                load_map_source(source)

    def test_legacy_memory_map_is_copied_once_without_geometry_changes(self):
        points = np.arange(300., dtype=np.float64).reshape(100, 3)
        original = points.copy()
        source = map_source(points)
        self.assertEqual(source['kind'], 'array')
        points[:] = -1.
        np.testing.assert_array_equal(load_map_source(source), original)


class RemoteRecoveryDispatch(unittest.TestCase):
    def proxy(self):
        proxy = RemoteRelocalizer(np.zeros((100, 3)), FixtureConfig(),
                                  worker_factory=fixture_factory)
        self.addCleanup(proxy.close)
        return proxy

    def test_persistent_child_keeps_confirmation_session_and_reset_clears_it(self):
        proxy = self.proxy()
        results = [proxy.observe({'tag': i}, np.eye(4), np.eye(4), time.monotonic(),
                                 time.monotonic()) for i in range(3)]
        self.assertEqual([r.confirmations for r in results], [1, 2, 3])
        self.assertEqual([r.accepted for r in results], [False, False, True])
        self.assertEqual(len({r.child_pid for r in results}), 1)
        self.assertNotEqual(results[0].child_pid, os.getpid())
        self.assertTrue(proxy.status()['alive'])
        proxy.reset()
        result = proxy.observe({'tag': 'new'}, np.eye(4), np.eye(4), time.monotonic(), 0.)
        self.assertFalse(result.accepted)
        self.assertEqual(result.confirmations, 1)
        # An arbitrary caller-side `now` never renews the original scan time.
        result = proxy.observe({}, np.eye(4), np.eye(4), time.monotonic()-2., 0.)
        self.assertFalse(result.accepted)
        self.assertEqual(result.confirmations, 0)

    def test_dispatch_close_interrupts_native_search_and_never_calls_completed(self):
        proxy = self.proxy()
        completed = []
        worker = RecoveryWorker(proxy, lambda *args: completed.append(args))
        self.addCleanup(worker.close)
        worker.submit(job({'delay_us': 5_000_000}))
        deadline = time.monotonic()+2.
        while not worker.busy and time.monotonic() < deadline:
            time.sleep(.005)
        self.assertTrue(worker.busy)
        # Give the request time to enter the child before closing its owner.
        time.sleep(.05)
        started = time.monotonic()
        worker.close()
        self.assertLess(time.monotonic()-started, 1.5)
        self.assertFalse(worker.thread.is_alive())
        self.assertFalse(proxy.status()['alive'])
        self.assertEqual(completed, [])


class RecoverySessionDispatch(unittest.TestCase):
    def test_latest_pending_job_token_reset_and_rejected_commit_clear_proof(self):
        entered, release, done = threading.Event(), threading.Event(), threading.Event()
        class Backend:
            config = FixtureConfig(max_scan_age=5.)
            def __init__(self):
                self.resets, self.seen = 0, []
            def reset(self):
                self.resets += 1
            def observe(self, points, *args):
                self.seen.append(points)
                if points == 1:
                    entered.set()
                    if not release.wait(2.):
                        raise RuntimeError('test release missing')
                return SimpleNamespace(accepted=False)
        backend = Backend()
        completed = []
        def complete(current, result, elapsed, error):
            completed.append((current.points, error))
            if current.points == 3:
                done.set()
                return False
            return True
        worker = RecoveryWorker(backend, complete)
        self.addCleanup(worker.close)
        worker.submit(job(1))
        self.assertTrue(entered.wait(1.))
        worker.submit(job(2, serial=2))
        worker.submit(job(3, serial=2))
        release.set()
        self.assertTrue(done.wait(1.))
        worker.close()
        self.assertEqual(backend.seen, [1, 3])
        self.assertEqual(completed, [(1, None), (3, None)])
        # First token, new serial, then rejected completion each clear history.
        self.assertEqual(backend.resets, 3)

    def test_expired_search_does_not_contribute_a_confirmation(self):
        done = threading.Event()
        class Backend:
            config = FixtureConfig(max_scan_age=.01)
            def __init__(self):
                self.resets = 0
            def reset(self):
                self.resets += 1
            def observe(self, *args):
                time.sleep(.025)
                return SimpleNamespace(accepted=True)
        backend, completed = Backend(), []
        def complete(*args):
            completed.append(args)
            done.set()
        worker = RecoveryWorker(backend, complete)
        self.addCleanup(worker.close)
        worker.submit(job(1))
        self.assertTrue(done.wait(1.))
        worker.close()
        self.assertIsNone(completed[0][1])
        self.assertEqual(completed[0][3], 'expired recovery computation')
        self.assertEqual(backend.resets, 2)

    def test_backend_reset_failure_does_not_kill_dispatch_or_reuse_token(self):
        first, second = threading.Event(), threading.Event()
        class Backend:
            config = FixtureConfig()
            def __init__(self):
                self.resets = 0
            def reset(self):
                self.resets += 1
                if self.resets <= 2:
                    raise RuntimeError('worker unavailable')
            def observe(self, *args):
                return SimpleNamespace(accepted=False)
        backend, completed = Backend(), []
        def complete(*args):
            completed.append(args)
            (first if len(completed) == 1 else second).set()
        worker = RecoveryWorker(backend, complete)
        self.addCleanup(worker.close)
        worker.submit(job(1))
        self.assertTrue(first.wait(1.))
        self.assertIn('worker unavailable', completed[0][3])
        self.assertIsNone(worker.token)
        worker.submit(job(2))
        self.assertTrue(second.wait(1.))
        worker.close()
        self.assertIsNone(completed[1][3])
        self.assertEqual(worker.token, (1, 1))


if __name__ == '__main__':
    unittest.main()
