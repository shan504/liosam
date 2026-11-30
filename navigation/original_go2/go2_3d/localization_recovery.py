"""Latest-only recovery dispatch; native search runs outside the ROS process."""
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
import threading
import time
from types import SimpleNamespace


def map_source(points):
    """Describe an existing immutable mmap without pickling its whole map.

    Keep the actual array offset for contiguous mmap views. Legacy in-memory
    maps still travel once at worker initialization, with unchanged coordinates.
    """
    import numpy as np

    values = np.asarray(points)
    owner = points
    mapped = None
    while isinstance(owner, np.ndarray):
        if isinstance(owner, np.memmap):
            mapped = owner
        owner = getattr(owner, 'base', None)
    if mapped is not None and values.flags.c_contiguous and not values.dtype.hasobject:
        path = Path(mapped.filename).resolve()
        stat = path.stat()
        offset = (int(mapped.offset) + values.__array_interface__['data'][0] -
                  mapped.__array_interface__['data'][0])
        return dict(kind='mmap', path=str(path), dtype=values.dtype.str,
                    shape=tuple(values.shape), offset=offset,
                    stat=(stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns))
    return dict(kind='array', points=np.array(values, copy=True))


class RemoteRelocalizer:
    """Small parent-side proxy; only the child imports/runs the native solver."""

    def __init__(self, points, config, *, worker_factory=None):
        if worker_factory is None:
            from native_worker import SpawnWorker
            worker_factory = SpawnWorker
        self._factory = worker_factory
        self._source = map_source(points)
        self._config = asdict(config) if is_dataclass(config) else dict(config)
        self.config = SimpleNamespace(**self._config)
        self._lifecycle_lock = threading.Lock()
        self._closed = False
        self._worker = None
        self._start_worker()

    def _start_worker(self):
        # Building the index may hold the native library's GIL, but it is now
        # in the child. Do not hold our lifecycle lock while waiting for it.
        worker = self._factory('recovery_backend', 'RecoveryBackend',
                               args=(self._source,), kwargs={'config': self._config})
        with self._lifecycle_lock:
            closed = self._closed
            if not closed:
                self._worker = worker
        if closed:
            worker.close()
            raise RuntimeError('recovery worker is closed')
        return worker

    def status(self):
        with self._lifecycle_lock:
            worker, closed = self._worker, self._closed
        return {'alive': False} if closed or worker is None else worker.status()

    def _current_worker(self):
        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError('recovery worker is closed')
            return self._worker

    def reset(self):
        worker = self._current_worker()
        # SpawnWorker recreates a timed-out/crashed child before dispatch.
        # Permit cold index setup here; observe still checks the ORIGINAL
        # scan time afterwards. A restart never replenishes scan freshness.
        worker.call('reset', timeout=max(2.0, worker.startup_timeout + .5))

    def observe(self, points, odom, correction, stamp, now):
        # The child takes its own monotonic `now` on dispatch, so time spent
        # transferring a scan cannot make an old input eligible for recovery.
        result = self._current_worker().call(
            'observe', points, odom, correction, stamp,
            timeout=max(2.0, self.config.max_scan_age + .5))
        return SimpleNamespace(**result)

    def close(self):
        with self._lifecycle_lock:
            if self._closed:
                return
            self._closed = True
            worker = self._worker
        if worker is not None:
            worker.close()


@dataclass(frozen=True)
class RecoveryJob:
    generation: int
    serial: int
    points: object
    odom: object
    correction: object
    source_odom: object
    stamp_ns: int
    received: float


class RecoveryWorker:
    def __init__(self, backend, completed):
        self.backend, self.completed = backend, completed
        self.lock = threading.Lock()
        self.event, self.stopping = threading.Event(), threading.Event()
        self._busy = threading.Event()
        self.pending = None
        self.token = None
        self.last_error = None
        self.thread = threading.Thread(target=self._run, name='localization-recovery', daemon=True)
        self.thread.start()

    @property
    def busy(self):
        return self._busy.is_set()

    def submit(self, job):
        with self.lock:
            if self.stopping.is_set():
                return
            self.pending = job
        self.event.set()

    def _reset(self):
        try:
            self.backend.reset()
            return True
        except Exception as failure:
            # A dead/closing child must not kill the dispatch thread or leave
            # a confirmation token that could be reused on another backend.
            self.token = None
            self.last_error = str(failure)
            return False

    def _run(self):
        while not self.stopping.is_set():
            self.event.wait()
            self.event.clear()
            with self.lock:
                job, self.pending = self.pending, None
            if self.stopping.is_set():
                return
            if job is None:
                continue
            self._busy.set()
            started = time.monotonic()
            try:
                token = job.generation, job.serial
                if token != self.token:
                    self.backend.reset()
                    self.token = token
                result = self.backend.observe(job.points, job.odom, job.correction,
                                              job.received, time.monotonic())
                maximum_age = getattr(getattr(self.backend, 'config', None), 'max_scan_age', 1.0)
                if time.monotonic()-job.received > maximum_age:
                    # An expensive search cannot contribute a stale frame to
                    # the next frame's temporal recovery proof.
                    self._reset()
                    result, error = None, 'expired recovery computation'
                else:
                    error = None
            except Exception as failure:
                result, error = None, str(failure)
                if not self.stopping.is_set():
                    self._reset()
            if not self.stopping.is_set():
                try:
                    eligible = self.completed(job, result, time.monotonic()-started, error)
                    if eligible is False:
                        self._reset()
                except Exception as failure:
                    # Keep the worker alive after a reporting/commit failure;
                    # no partially verified session may survive the error.
                    self.last_error = str(failure)
                    self._reset()
            self._busy.clear()

    def close(self):
        self.stopping.set()
        self.event.set()
        close = getattr(self.backend, 'close', None)
        try:
            if close is not None:
                # Interrupt an in-flight native call before joining its
                # waiter; shutdown cannot depend on an unbounded GICP search.
                close()
        finally:
            self.thread.join()
