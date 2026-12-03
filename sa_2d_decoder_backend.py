"""Native decoder wrapper for single-container, unit-height instances."""

import ctypes
import weakref


class _Box(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int32), ("orient_start", ctypes.c_int32),
                ("orient_count", ctypes.c_int32), ("volume", ctypes.c_int64),
                ("value", ctypes.c_double)]


class _Orientation(ctypes.Structure):
    _fields_ = [("width", ctypes.c_int64), ("height", ctypes.c_int64),
                ("original_index", ctypes.c_int32)]


class _Result(ctypes.Structure):
    _fields_ = [("box", ctypes.c_int32), ("orientation", ctypes.c_int32),
                ("x", ctypes.c_int64), ("y", ctypes.c_int64)]


class Decoder:
    def __init__(self, inst, library_path):
        containers = inst["containers"]
        if len(containers) != 1 or containers[0]["dims"][2] != 1:
            raise ValueError("C decoder requires exactly one unit-height container")
        self.width, self.height, _ = containers[0]["dims"]
        boxes = inst["boxes"]
        if (not boxes or len(boxes) > (2**31 - 1) // 2 or
                not all(isinstance(d, int) and 0 < d <= 2**30
                        for d in (self.width, self.height))):
            raise ValueError("C decoder requires positive integer dimensions <= 2**30")
        types = {}
        native_boxes = []
        native_orientations = []
        for box in boxes:
            if not all(isinstance(d, int) and 0 < d <= 2**30 for d in box["dims"]):
                raise ValueError("C decoder requires positive integer dimensions <= 2**30")
            if box["vol"] > 2**63 - 1:
                raise ValueError("C decoder box volume exceeds its integer range")
            type_id = types.setdefault(box["type"], len(types))
            orientations = inst["orient_by_kt"][0, box["type"]]
            start = len(native_orientations)
            for dims in orientations:
                if dims[2] != 1:
                    raise ValueError("C decoder requires unit-height orientations")
                native_orientations.append(_Orientation(
                    dims[0], dims[1], box["orientations"].index(dims)))
            native_boxes.append(_Box(type_id, start, len(orientations),
                                     box["vol"], box["value"]))
        self.n = len(boxes)
        self.ntypes = len(types)
        self.boxes = (_Box * self.n)(*native_boxes)
        self.orientations = (_Orientation * len(native_orientations))(*native_orientations)
        self.results = (_Result * self.n)()
        self.order = (ctypes.c_int32 * self.n)()
        self.preferences = (ctypes.c_int32 * self.n)()
        self.variable_preferences = any(b.orient_count > 1 for b in native_boxes)
        self.value = ctypes.c_double()
        self.library = ctypes.CDLL(str(library_path))
        self.decode_native = self.library.decode_2d
        self.decode_native.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int64, ctypes.c_int64,
            ctypes.POINTER(_Box), ctypes.POINTER(_Orientation),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32, ctypes.POINTER(_Result), ctypes.POINTER(ctypes.c_double)]
        self.decode_native.restype = ctypes.c_int32
        self.extra_args = ()
        if hasattr(self.library, "decode_2d_workspace"):
            create = self.library.create_2d_workspace
            create.argtypes = [ctypes.c_int32, ctypes.c_int32]
            create.restype = ctypes.c_void_p
            release = self.library.free_2d_workspace
            release.argtypes = [ctypes.c_void_p]
            release.restype = None
            workspace = create(self.n, self.ntypes)
            if not workspace:
                raise MemoryError("Could not allocate decoder workspace")
            weakref.finalize(self, release, workspace)
            decode = self.library.decode_2d_workspace
            decode.argtypes = self.decode_native.argtypes + [ctypes.c_int32, ctypes.c_void_p]
            decode.restype = ctypes.c_int32
            self.decode_native = decode
            self.extra_args = (inst.get("contact_points", 1), workspace)
        elif inst.get("contact_points", 1) > 1:
            try:
                contact_decode = self.library.decode_2d_contact
            except AttributeError as exc:
                raise RuntimeError(f"Rebuild {library_path} from sa_2d_decoder.c for contact scoring") from exc
            contact_decode.argtypes = self.decode_native.argtypes + [ctypes.c_int32]
            contact_decode.restype = ctypes.c_int32
            self.decode_native = contact_decode
            self.extra_args = (inst["contact_points"],)

    def score(self, sol, ep_limit):
        """Return value and count; result rows are valid until the next decode."""
        if sol["cont_order"] != [0]:
            raise ValueError("C decoder requires one container in the solution")
        if len(sol["order"]) != self.n or len(sol["orient"]) != self.n:
            raise ValueError("C decoder requires one order and preference per box")
        self.order[:] = sol["order"]
        if self.variable_preferences:
            self.preferences[:] = sol["orient"]
        limit = min(ep_limit, 2 * self.n + 1) if ep_limit > 0 else max(ep_limit, -1)
        count = self.decode_native(
            self.n, self.ntypes, self.width, self.height, self.boxes,
            self.orientations, self.order, self.preferences, limit, self.results,
            ctypes.byref(self.value), *self.extra_args)
        if count < 0:
            raise RuntimeError(f"C decoder failed with status {count}")
        return self.value.value, count

    def packed_ids(self, count):
        return {self.results[i].box for i in range(count)}

    def decode(self, sol, ep_limit):
        value, count = self.score(sol, ep_limit)
        return {r.box: (0, r.orientation, (r.x, r.y, 0))
                for r in self.results[:count]}, value
