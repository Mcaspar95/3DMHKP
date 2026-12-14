"""Complete 2D/3D orthogonal knapsack upper-bound stack."""
from .api import prepare, build_model, solve, solve_all, solve_isolated
from .models import Model, STAGES
__version__ = '1.5.0'
__all__ = ['prepare','build_model','solve','solve_all','solve_isolated','Model','STAGES']

from .exact import solve_exact, packing_oracle, validate_packing
__all__ += ["solve_exact", "packing_oracle", "validate_packing"]

from .deferred import solve_deferred
__all__ += ["solve_deferred"]
