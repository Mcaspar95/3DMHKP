"""Standalone exact bound stack; native backend by default."""
from .packing_bound_stack import build as _build
from .packing_bound_candidates import certified_lp, exact_volume_upper, DEFAULT_FAMILIES, FAMILIES
from .packing_bounds import run_bound, METHODS, MODES
from .packing_cp_utils import compact_rows
__version__='0.1.0'

def build(container,items,rotate=False,stage='enhanced',**kwargs):
    """Return profits, CSR rows, capacities and certificate metadata.

    items is a sequence of (three integer dimensions, profit) pairs.
    deadline, if supplied, is an absolute time.perf_counter() deadline.
    """
    return _build(container,items,rotate,stage,**kwargs)

__all__=['build','certified_lp','exact_volume_upper','run_bound','compact_rows','METHODS','MODES','DEFAULT_FAMILIES','FAMILIES']
