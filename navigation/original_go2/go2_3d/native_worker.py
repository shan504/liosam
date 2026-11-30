"""Bounded, persistent spawn workers for native operations that may hold the GIL.

No ROS objects or navigation authority cross this boundary. Callers retain the
measurement timestamps, deadlines and acceptance/commit checks. There is one
in-flight request, and a timed-out process is discarded before accepting work.
"""
import importlib
import multiprocessing
import os
import queue
import threading
import time


class WorkerError(RuntimeError):
    pass


class _ReadyAfterDeadline(WorkerError):
    """A rebuilt backend is healthy, but this caller's old input expired."""


def _serve(module_name, class_name, args, kwargs, requests, replies):
    try:
        backend = getattr(importlib.import_module(module_name), class_name)(*args, **kwargs)
        replies.put(('ready', os.getpid(), dict(getattr(backend, 'worker_info', {}))))
    except BaseException as error:
        replies.put(('startup_error', type(error).__name__, str(error)))
        return
    while True:
        request = requests.get()
        if request is None:
            return
        serial, method, args, kwargs = request
        try:
            result = getattr(backend, method)(*args, **kwargs)
            replies.put(('result', serial, result))
        except Exception as error:
            # Return ordinary data, never deserialize an exception that might
            # import Open3D or ROS into the receiving process.
            replies.put(('error', serial, (type(error).__name__, str(error))))


class SpawnWorker:
    def __init__(self, module_name, class_name, *, args=(), kwargs=None, startup_timeout=30.0):
        self.spec = (module_name, class_name, args, kwargs or {})
        self.startup_timeout = float(startup_timeout)
        if not 0 < self.startup_timeout < float('inf'):
            raise ValueError('Worker startup timeout must be finite and positive')
        self._context = multiprocessing.get_context('spawn')
        self._calls = threading.Lock()
        self._lifecycle = threading.Lock()
        self._closed = threading.Event()
        self._process = self._requests = self._replies = None
        self._serial = 0
        self._backend_info = {}
        self._last_elapsed = None
        self._last_error = None
        self._start()

    def status(self):
        process = self._process
        try:
            alive = process is not None and process.is_alive()
        except (ValueError, AssertionError):
            alive = False
        return dict(parent_pid=os.getpid(), worker_pid=None if process is None else process.pid,
                    alive=alive, closed=self._closed.is_set(),
                    backend_info=dict(self._backend_info),
                    last_elapsed_s=self._last_elapsed, error=self._last_error)

    def _stop_locked(self):
        process = self._process
        self._process = None
        if process is not None:
            if process.is_alive():
                process.terminate()
            process.join(timeout=0.5)
            if process.is_alive():
                process.kill()
                process.join(timeout=0.5)
        for channel in (self._requests, self._replies):
            if channel is not None:
                # A killed worker must not leave shutdown waiting for an IPC
                # feeder to flush a payload into a pipe with no reader.
                channel.cancel_join_thread()
                channel.close()
        self._requests = self._replies = None

    def _start(self):
        with self._lifecycle:
            if self._closed.is_set():
                raise WorkerError('Native worker is closed')
            self._stop_locked()
            self._requests = self._context.Queue(maxsize=1)
            self._replies = self._context.Queue(maxsize=1)
            self._process = self._context.Process(
                target=_serve, args=(*self.spec, self._requests, self._replies), daemon=True)
            try:
                self._process.start()
                reply = self._wait(self._replies, self._process,
                                   time.monotonic() + self.startup_timeout)
                if reply[0] != 'ready':
                    raise WorkerError('Native worker initialization failed: ' + str(reply[1:]))
                self._backend_info = reply[2]
            except BaseException:
                self._stop_locked()
                raise

    def _wait(self, replies, process, deadline):
        while not self._closed.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise WorkerError('Native worker deadline exceeded')
            try:
                return replies.get(timeout=min(remaining, 0.05))
            except queue.Empty:
                if not process.is_alive():
                    raise WorkerError('Native worker exited without a result')
            except (ValueError, OSError, EOFError) as error:
                raise WorkerError('Native worker transport closed') from error
        raise WorkerError('Native worker is closed')

    def call(self, method, *args, timeout=2.0, **kwargs):
        timeout = float(timeout)
        if not 0 < timeout < float('inf'):
            raise WorkerError('Native worker call needs a finite positive deadline')
        started = time.monotonic()
        if not self._calls.acquire(timeout=timeout):
            raise WorkerError('Native worker busy; no request was queued')
        try:
            if self._closed.is_set():
                raise WorkerError('Native worker is closed')
            process = self._process
            if process is None or not process.is_alive():
                self._start()
            # Recovery/startup never replenishes the caller's source deadline.
            deadline = started + timeout
            if time.monotonic() >= deadline:
                raise _ReadyAfterDeadline('Native worker became ready after the call deadline')
            with self._lifecycle:
                if self._closed.is_set() or self._process is None:
                    raise WorkerError('Native worker is closed')
                process, requests, replies = self._process, self._requests, self._replies
            self._serial += 1
            serial = self._serial
            requests.put_nowait((serial, method, args, kwargs))
            reply = self._wait(replies, process, deadline)
            if self._closed.is_set():
                raise WorkerError('Native worker is closed')
            if time.monotonic() > deadline:
                raise WorkerError('Native worker result arrived after the call deadline')
            if reply[0] not in ('result', 'error') or reply[1] != serial:
                raise WorkerError('Native worker returned an unexpected request identity')
            if reply[0] == 'error':
                raise WorkerError('Native worker operation failed: %s: %s' % reply[2])
            self._last_error = None
            return reply[2]
        except _ReadyAfterDeadline as error:
            # Keep the warmed backend for the next *fresh* scan; otherwise a
            # cold start longer than the input budget would restart forever.
            self._last_error = str(error)
            raise
        except (WorkerError, queue.Full, OSError, EOFError, ValueError) as error:
            self._last_error = str(error)
            with self._lifecycle:
                self._stop_locked()
            if isinstance(error, WorkerError):
                raise
            raise WorkerError('Native worker transport failure: ' + str(error)) from error
        finally:
            self._last_elapsed = time.monotonic() - started
            self._calls.release()

    def close(self):
        # Setting the event first wakes a concurrent call/startup wait. No
        # callback may commit a result after its owner has closed this worker.
        self._closed.set()
        with self._lifecycle:
            self._stop_locked()
