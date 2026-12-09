"""Exact decomposed 3DKP search using the enhanced native bound stack."""
from .exact import solve_exact as _solve_exact, packing_oracle, validate_packing
from .api import prepare

def solve_exact(instance,time_limit=30,stage='enhanced',**kwargs):
    return _solve_exact(instance,time_limit=time_limit,stage=stage,**kwargs)

__all__=['solve_exact','packing_oracle','validate_packing','prepare']
