"""ctypes packing-DAG kernels with persistent buffers and a cached native build."""
import ctypes
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile


@lru_cache(maxsize=1)
def library():
    source = Path(__file__).with_suffix('.c')
    compiler = shutil.which('cc')
    if compiler is None:
        raise RuntimeError('Native graph kernels require a C compiler')
    digest = hashlib.sha256(source.read_bytes() + platform.platform().encode()).hexdigest()[:20]
    suffix = '.dylib' if platform.system() == 'Darwin' else '.so'
    path = Path(tempfile.gettempdir()) / f'3dkp-graph-{digest}{suffix}'
    if not path.exists():
        # Compile to a unique path before atomically publishing (concurrent workers).
        with tempfile.TemporaryDirectory(prefix='3dkp-graph-build-') as build:
            staged = Path(build) / ('graph' + suffix)
            subprocess.run([compiler, '-O3', '-std=c99', '-shared', '-fPIC',
                            str(source), '-o', str(staged)], check=True, capture_output=True)
            staged.replace(path)
    lib = ctypes.CDLL(str(path))
    ip = ctypes.POINTER(ctypes.c_int); dp = ctypes.POINTER(ctypes.c_double)
    lib.ng_create.argtypes = [ctypes.c_int, ctypes.c_int, dp, ip]
    lib.ng_create.restype = ctypes.c_void_p
    lib.ng_free.argtypes = [ctypes.c_void_p]; lib.ng_free.restype = None
    lib.ng_set.argtypes = [ctypes.c_void_p] + [ctypes.c_int]*4
    lib.ng_set.restype = ctypes.c_int
    lib.ng_decode.argtypes = [ctypes.c_void_p, dp]; lib.ng_decode.restype = ctypes.c_int
    lib.ng_can_insert.argtypes = [ctypes.c_void_p] + [ctypes.c_int]*3
    lib.ng_can_insert.restype = ctypes.c_int
    lib.ng_critical.argtypes = [ctypes.c_void_p, dp, ctypes.c_int, ctypes.c_int, ip]
    lib.ng_critical.restype = ctypes.c_int
    lib.ng_decode_batch.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, dp, ip]
    lib.ng_decode_batch.restype = None
    return lib


class NativeGraph:
    def __init__(self, n, dims, edges):
        self.handle = None
        if n < 0 or n > (2**31-1)//3 or len(edges) > (2**31-1)//3:
            raise ValueError('Invalid graph size')
        values = [dims[i][a] for i in range(n) for a in range(3)]
        if any(not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError('Dimensions must be finite and positive')
        # Preserve exact integer arithmetic for the standard integer instances.
        if all(isinstance(v, int) for v in values) and any(sum(dims[i][a] for i in range(n)) > 2**53 for a in range(3)):
            raise ValueError('Integer path sums exceed exact native double range')
        if any(not (0 <= u < n and 0 <= v < n and 0 <= a < 3) for u, v, a in edges):
            raise ValueError('Invalid edge')
        self.n, self.m = n, len(edges)
        self.lib = library()
        dims_buffer = (ctypes.c_double * (3*n))(*values)
        edge_buffer = (ctypes.c_int * (3*self.m))(*(v for edge in edges for v in edge))
        self.handle = self.lib.ng_create(n, self.m, dims_buffer, edge_buffer)
        if not self.handle:
            raise MemoryError('Native graph allocation failed')
        self.output = (ctypes.c_double * (3*n))()
        self.current = (ctypes.c_double * (3*n))()
        self.selected = (ctypes.c_int * self.m)()

    def _handle(self):
        if not self.handle:
            raise RuntimeError('Native graph is closed')
        return self.handle

    def close(self):
        if self.handle:
            self.lib.ng_free(self.handle)
            self.handle = None

    def __del__(self):
        self.close()

    def set_edge(self, k, edge):
        if self.lib.ng_set(self._handle(), k, *edge) < 0:
            raise ValueError('Invalid edge update')

    def decode(self):
        if not self.lib.ng_decode(self._handle(), self.output):
            return None
        return [[self.output[3*i+a] for a in range(3)] for i in range(self.n)]

    def can_insert(self, u, v, axis):
        result = self.lib.ng_can_insert(self._handle(), u, v, axis)
        if result < 0:
            raise ValueError('Invalid destination edge')
        return bool(result)

    def critical_edges(self, positions, target, axis):
        for i in range(self.n):
            for a in range(3):
                self.current[3*i+a] = positions[i][a]
        count = self.lib.ng_critical(self._handle(), self.current, target, axis, self.selected)
        if count < 0:
            raise ValueError('Invalid critical-path target')
        return list(self.selected[:count])
