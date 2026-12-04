"""Lazy ctypes interface to the optional native decoder kernels."""
from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path


class CBox(ctypes.Structure):
    _fields_ = [(name, ctypes.c_int) for name in
                ("item", "x", "y", "z", "dx", "dy", "dz")]


class DPoint(ctypes.Structure):
    _fields_ = [(name, ctypes.c_double) for name in ("x", "y", "z")]


class NativeDecoder:
    def __init__(self):
        source = Path(__file__).with_name("native_decoder.c")
        compiler = shutil.which("cc")
        if compiler is None:
            raise RuntimeError("no C compiler")
        digest = hashlib.sha256(source.read_bytes() + platform.platform().encode()).hexdigest()[:16]
        suffix = ".dylib" if platform.system() == "Darwin" else ".so"
        library = Path(tempfile.gettempdir()) / f"3dkp-native-{digest}{suffix}"
        if not library.exists():
            command = [compiler, "-O3", "-std=c99", "-shared", str(source), "-o", str(library)]
            if platform.system() != "Darwin":
                command.insert(4, "-fPIC")
            subprocess.run(command, check=True, capture_output=True)
        self.lib = ctypes.CDLL(str(library))
        ip = ctypes.POINTER(ctypes.c_int); dp = ctypes.POINTER(ctypes.c_double)
        self.lib.nd_greedy.argtypes = [ctypes.c_int, ip, dp, ctypes.c_double, ip, ctypes.c_int,
                                       ctypes.POINTER(CBox)]
        self.lib.nd_greedy.restype = ctypes.c_int
        self.lib.nd_two_opt.argtypes = [ip, ctypes.c_int, dp, ctypes.c_int]
        self.lib.nd_two_opt.restype = None
        self.lib.nd_sequence_triple.argtypes = [ctypes.c_int, ip, ip, ip,
                                                ctypes.POINTER(CBox)]
        self.lib.nd_sequence_triple.restype = None
        self.lib.nd_anchor_pack.argtypes = [ctypes.c_int, ip, ip, dp,
                                            ctypes.c_double, ip, ip,
                                            ctypes.POINTER(CBox)]
        self.lib.nd_anchor_pack.restype = ctypes.c_int
        self.lib.nd_absolute_relax.argtypes = [ctypes.c_int, ip, dp, ip, dp,
                                               ctypes.c_int, ctypes.c_double,
                                               ctypes.POINTER(DPoint)]
        self.lib.nd_absolute_relax.restype = None
        self._cost_matrices = {}

    def greedy(self, order, items, weights, capacity, container, allow_rotations=True):
        n = len(order)
        dims = (ctypes.c_int * (3*n))(*(x for i in order for x in items[i]))
        ws = (ctypes.c_double * n)(*(float(weights.get(i, 0.0)) for i in order))
        cont = (ctypes.c_int * 3)(*container)
        output = (CBox * n)()
        count = self.lib.nd_greedy(n, dims, ws, -1.0 if capacity is None else capacity,
                                   cont, int(allow_rotations), output)
        if count < 0:
            raise MemoryError("native greedy allocation failed")
        return [(order[b.item], (b.x,b.y,b.z), (b.dx,b.dy,b.dz)) for b in output[:count]]

    def two_opt(self, route, costs):
        stride = max(route) + 1
        key = (id(costs), stride)
        entry = self._cost_matrices.get(key)
        matrix = None if entry is None or entry[0] is not costs else entry[1]
        if matrix is None:
            matrix = (ctypes.c_double * (stride*stride))()
            for (a,b), value in costs.items():
                if a < stride and b < stride: matrix[a*stride+b] = value
            self._cost_matrices[key] = (costs, matrix)
        values = (ctypes.c_int * len(route))(*route)
        self.lib.nd_two_opt(values, len(route), matrix, stride)
        return list(values)

    def sequence_triple(self, order, dims_by_index, ranks, _container):
        n = len(order)
        dims = (ctypes.c_int * (3*n))(
            *(value for index in order for value in dims_by_index[index]))
        rank_a = (ctypes.c_int * n)(*(ranks[0][index] for index in order))
        rank_c = (ctypes.c_int * n)(*(ranks[2][index] for index in order))
        output = (CBox * n)()
        self.lib.nd_sequence_triple(n, dims, rank_a, rank_c, output)
        return [(order[i], (box.x, box.y, box.z))
                for i, box in enumerate(output)]

    def anchor_pack(self, order, dims_by_index, anchors, weights, capacity, container):
        """Decode historical absolute anchors in the supplied insertion order."""
        if not order:
            return []
        indices = sorted(dims_by_index)
        local = {index: position for position, index in enumerate(indices)}
        n = len(indices)
        insertion = (ctypes.c_int * n)(*(local[index] for index in order))
        dims = (ctypes.c_int * (3*n))(
            *(value for index in indices for value in dims_by_index[index]))
        ws = (ctypes.c_double * n)(*(float(weights.get(index, 0.0)) for index in indices))
        loc = (ctypes.c_int * (3*n))(
            *(int(value) for index in indices for value in anchors[index]))
        cont = (ctypes.c_int * 3)(*container)
        output = (CBox * n)()
        count = self.lib.nd_anchor_pack(
            n, insertion, dims, ws, -1.0 if capacity is None else float(capacity),
            cont, loc, output)
        return [(indices[box.item], (box.x,box.y,box.z), (box.dx,box.dy,box.dz))
                for box in output[:count]]

    def absolute_relax(self, order, dims_by_index, revenues, container,
                       positions, iterations, attraction=0.01):
        n = len(order)
        dims = (ctypes.c_int * (3*n))(
            *(value for index in order for value in dims_by_index[index]))
        profit = (ctypes.c_double * n)(*(float(revenues[index]) for index in order))
        cont = (ctypes.c_int * 3)(*container)
        initial = (ctypes.c_double * (3*n))(
            *(value for index in order for value in positions[index]))
        output = (DPoint * n)()
        self.lib.nd_absolute_relax(n, dims, profit, cont, initial, iterations,
                                   attraction, output)
        return {order[i]: (point.x, point.y, point.z)
                for i, point in enumerate(output)}


if os.environ.get("THREEDKP_DISABLE_NATIVE"):
    BACKEND = None
else:
    try:
        BACKEND = NativeDecoder()
    except Exception:
        BACKEND = None
