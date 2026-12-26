import json
import os
from hroch2 import SymbolicRegressor as HROCH2_10s
from symbolic_utils import complexity as cplx
import sympy as sp

_extra = json.loads(os.environ.get('HROCH2_PARAMS_JSON', '{}') or '{}')

# Create the pipeline for the model
eval_kwargs = {'scale_x': False, 'scale_y': False}
est = HROCH2_10s(time_limit=10.0, num_threads=1, **_extra)


def model(est):
    return str(est.sexpr_)


def complexity(est):
    try:
        return int(cplx(sp.parse_expr(est.sexpr_)))
    except Exception:
        return int(est.best_model_.ast_length)
