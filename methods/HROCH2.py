"""Unified parameterized SRBench method template for hroch2.

prepare_srbench.py materializes this template as <METHOD_NAME>.py (e.g. HROCH2_1s.py,
HROCH2_15s.py, HROCH2_1m.py) inside srbench/experiment/methods/ for any requested time_limit.
"""

import json
import os
from hroch2 import SymbolicRegressor as __METHOD_CLASS__
from symbolic_utils import complexity as cplx
import sympy as sp

_extra = json.loads(os.environ.get("HROCH2_PARAMS_JSON", "{}") or "{}")
_time_limit = float(os.environ.get("HROCH2_TIME_LIMIT", "__TIME_LIMIT__"))

# Create the pipeline for the model
eval_kwargs = {"scale_x": False, "scale_y": False}
est = __METHOD_CLASS__(time_limit=_time_limit, num_threads=1, **_extra)


def model(est):
    return str(est.sexpr_)


def complexity(est):
    try:
        return int(cplx(sp.parse_expr(est.sexpr_)))
    except Exception:
        return int(est.best_model_.ast_length)
