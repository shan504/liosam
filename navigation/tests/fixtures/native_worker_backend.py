"""Native-call stand-in: PyDLL deliberately retains the *child's* Python GIL."""
import ctypes
import os


class Backend:
    def __init__(self, startup_delay_us=0):
        self.worker_info = {'fixture': 'holds_child_gil'}
        if startup_delay_us:
            self.block_gil(startup_delay_us, None)

    def echo(self, value):
        return dict(pid=os.getpid(), value=value)

    def block_gil(self, microseconds, value):
        function = ctypes.PyDLL(None).usleep
        function.argtypes = [ctypes.c_uint]
        function.restype = ctypes.c_int
        function(microseconds)
        return value

    def crash(self):
        os._exit(23)

    def fail(self):
        raise ValueError('deliberate backend failure')
