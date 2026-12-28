"""ODEBench Dynamical System Identification Benchmark (d'Ascoli et al., ICLR 2024).

Official dataset: sdascoli/odeformer/odeformer/odebench/strogatz_extended.json (63 curated ODEs, 1D-4D).
Official protocol (ODEFormer / ODEBench, arXiv:2310.05573):
  - 63 ODE systems with official constants, time grids, and 2 prescribed initial conditions per ODE.
  - Perturbation regimes: clean (sigma=0.0) and 5% multiplicative Gaussian noise (sigma=0.05),
    with deterministic noise realization per (ode_id, init_idx, noise).
  - Derivative estimation: central finite differences (clean) / Savitzky-Golay filter (noisy).
  - Per-dimension symbolic regression dx_k/dt = f_k(x_0, ..., x_{d-1}), followed by numerical
    re-integration via scipy.integrate.solve_ivp (LSODA) from the initial condition over the
    official time horizon.
  - Headline metric: fraction of trajectories achieving R^2 > 0.9 (`r2_gt_09`), alongside
    median/mean trajectory R^2, derivative R^2, integration success rate, and total AST length.
  - In-run baseline: SINDy-style degree-3 polynomial ridge/thresholded regression on identical splits.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import warnings

import numpy as np
from joblib import Parallel, delayed
from scipy.integrate import solve_ivp
from scipy.signal import savgol_filter
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import PolynomialFeatures

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.common import (
    load_extra_params,
    parse_time_limit,
    regression_metrics,
    safe_download,
    save_records,
    shard_items,
)

ODEBENCH_JSON_URL = (
    "https://raw.githubusercontent.com/sdascoli/odeformer/main/"
    "odeformer/odebench/strogatz_extended.json"
)
UPSTREAM_ODEBENCH_JSON = ROOT / "upstream" / "odeformer" / "odeformer" / "odebench" / "strogatz_extended.json"


def load_odebench_systems(cache_dir: Path | None = None) -> list[dict]:
    """Load official 63-ODE ODEBench dataset, preferring the pinned upstream/odeformer submodule."""
    if UPSTREAM_ODEBENCH_JSON.is_file():
        return json.loads(UPSTREAM_ODEBENCH_JSON.read_text(encoding="utf-8"))
    cdir = cache_dir if cache_dir is not None else Path("odebench_cache")
    cdir.mkdir(parents=True, exist_ok=True)
    path = safe_download(ODEBENCH_JSON_URL, cdir / "strogatz_extended.json")
    return json.loads(path.read_text(encoding="utf-8"))


def _estimate_derivatives(t: np.ndarray, X: np.ndarray, noise: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (X_smooth, dX_dt) using Savitzky-Golay for noisy data or np.gradient for clean data."""
    n = len(t)
    dt = float(np.median(np.diff(t)))
    if noise <= 0.0 or n < 15:
        dX = np.gradient(X, t, axis=0, edge_order=2 if n >= 3 else 1)
        return X, dX

    # Adaptive odd Savitzky-Golay window (~5-11% of trajectory length, clamped to [7, 31])
    win = int(round(0.07 * n))
    win = max(7, min(31, win))
    if win % 2 == 0:
        win += 1
    win = min(win, n if n % 2 == 1 else n - 1)
    poly = min(3, win - 2)
    X_sm = savgol_filter(X, window_length=win, polyorder=poly, deriv=0, axis=0)
    dX = savgol_filter(X, window_length=win, polyorder=poly, deriv=1, delta=dt, axis=0)
    return X_sm, dX


def _integrate_rhs(rhs_fn, t: np.ndarray, x0: np.ndarray, max_wall_s: float = 2.0) -> tuple[np.ndarray | None, bool]:
    """Integrate predicted ODE with LSODA and a strict wall-clock and blow-up guard."""
    t_start = time.perf_counter()
    scale = max(10.0 * float(np.max(np.abs(x0))) + 10.0, 1e3)
    bound = max(1e4 * scale, 1e6)

    def safe_rhs(_ti: float, state: np.ndarray) -> np.ndarray:
        if time.perf_counter() - t_start > max_wall_s:
            raise TimeoutError("ODE integration wall-clock limit")
        if not np.all(np.isfinite(state)) or np.max(np.abs(state)) > bound:
            raise ValueError("ODE trajectory diverged")
        out = np.asarray(rhs_fn(state), dtype=np.float64).ravel()
        if not np.all(np.isfinite(out)):
            raise ValueError("Non-finite RHS evaluation")
        return np.clip(out, -1e9, 1e9)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sol = solve_ivp(
                safe_rhs,
                (float(t[0]), float(t[-1])),
                np.asarray(x0, dtype=np.float64),
                t_eval=t,
                method="LSODA",
                rtol=1e-5,
                atol=1e-7,
            )
        if sol.success and sol.y.shape == (len(x0), len(t)) and np.all(np.isfinite(sol.y)):
            return sol.y.T, True
    except Exception:
        pass
    return None, False


def _trajectory_r2(y_true: np.ndarray, y_pred: np.ndarray | None) -> float:
    """Compute ODEBench trajectory R^2 across all state dimensions."""
    if y_pred is None or y_pred.shape != y_true.shape or not np.all(np.isfinite(y_pred)):
        return float("nan")
    r2s = []
    for k in range(y_true.shape[1]):
        m = regression_metrics(y_true[:, k], y_pred[:, k])
        r2s.append(m["r2"])
    if not r2s or not all(np.isfinite(v) for v in r2s):
        return float("nan")
    return float(np.mean(r2s))


def eval_ode_task(
    system: dict,
    init_idx: int,
    noise: float,
    time_sec: float,
    time_label: str,
    seed: int,
    extra_params: dict,
    include_sindy: bool = True,
) -> list[dict]:
    from hroch2 import SymbolicRegressor

    ode_id = int(system["id"])
    dim = int(system["dim"])
    sols = system.get("solutions", [[]])[0]
    if init_idx >= len(sols):
        return []
    sol = sols[init_idx]
    if not sol.get("success", False):
        return []

    t = np.asarray(sol["t"], dtype=np.float64)
    X_clean = np.asarray(sol["y"], dtype=np.float64).T  # shape (T, dim)
    if X_clean.ndim == 1:
        X_clean = X_clean.reshape(-1, 1)
    if len(t) < 10 or X_clean.shape[1] != dim:
        return []

    # Deterministic multiplicative Gaussian noise matching ODEFormer/ODEBench protocol
    rng = np.random.default_rng(10000 + ode_id * 97 + init_idx * 13 + int(round(noise * 10000)))
    if noise > 0.0:
        X_obs = X_clean * (1.0 + rng.normal(0.0, noise, size=X_clean.shape))
    else:
        X_obs = X_clean.copy()

    X_sm, dX_est = _estimate_derivatives(t, X_obs, noise)
    x0 = X_sm[0].copy()
    feat_names = [f"x_{k}" for k in range(dim)]

    # --- HROCH2 per-dimension ODE discovery ---
    t0 = time.perf_counter()
    regs = []
    eqs = []
    deriv_r2s = []
    total_ast = 0
    err = ""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for k in range(dim):
                reg = SymbolicRegressor(
                    time_limit=time_sec,
                    num_threads=1,
                    random_state=seed + k,
                    **extra_params,
                )
                reg.fit(X_sm, dX_est[:, k])
                regs.append(reg)
                dp = reg.predict(X_sm)
                deriv_r2s.append(regression_metrics(dX_est[:, k], dp)["r2"])
                eqs.append(reg.best_model_.format_equation(feat_names) if hasattr(reg, "best_model_") else str(reg.sexpr_))
                total_ast += int(reg.best_model_.ast_length) if hasattr(reg, "best_model_") else 0
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
    fit_s = time.perf_counter() - t0

    if not err and len(regs) == dim:
        def hroch_rhs(state: np.ndarray) -> np.ndarray:
            row = state.reshape(1, -1)
            return np.array([float(r.predict(row)[0]) for r in regs], dtype=np.float64)

        traj_pred, int_ok = _integrate_rhs(hroch_rhs, t, x0)
    else:
        traj_pred, int_ok = None, False

    r2_traj = _trajectory_r2(X_clean, traj_pred)
    rows = [
        {
            "suite": "odebench",
            "algorithm": f"HROCH2_{time_label}",
            "ode_id": ode_id,
            "description": str(system.get("eq_description", ""))[:80],
            "dim": dim,
            "init_idx": init_idx,
            "noise": noise,
            "seed": seed,
            "fit_time_s": fit_s,
            "r2_deriv": float(np.mean(deriv_r2s)) if deriv_r2s else float("nan"),
            "r2_traj": r2_traj,
            "r2_zero": max(r2_traj, 0.0) if np.isfinite(r2_traj) else 0.0,
            "r2_gt_09": int(np.isfinite(r2_traj) and r2_traj > 0.9),
            "r2_gt_099": int(np.isfinite(r2_traj) and r2_traj > 0.99),
            "integration_ok": int(int_ok),
            "ast_length": total_ast,
            "equation": " | ".join(eqs),
            "error": err,
        }
    ]

    # --- In-run SINDy-Poly3 baseline on identical smoothed trajectories ---
    if include_sindy:
        ts0 = time.perf_counter()
        try:
            poly = PolynomialFeatures(degree=3, include_bias=True)
            Phi = poly.fit_transform(X_sm)
            coefs = []
            s_dr2s = []
            for k in range(dim):
                mdl = RidgeCV(alphas=np.logspace(-6, 2, 17))
                mdl.fit(Phi, dX_est[:, k])
                # STLSQ-style small-coefficient thresholding
                w = mdl.coef_.copy()
                w[np.abs(w) < 1e-3 * max(1.0, float(np.max(np.abs(w))))] = 0.0
                coefs.append((mdl.intercept_, w))
                dp = Phi @ w + mdl.intercept_
                s_dr2s.append(regression_metrics(dX_est[:, k], dp)["r2"])

            def sindy_rhs(state: np.ndarray) -> np.ndarray:
                phi = poly.transform(state.reshape(1, -1))[0]
                return np.array([float(phi @ w + b) for b, w in coefs], dtype=np.float64)

            s_traj, s_ok = _integrate_rhs(sindy_rhs, t, x0)
            s_r2 = _trajectory_r2(X_clean, s_traj)
            s_err = ""
        except Exception as exc:
            s_ok, s_r2, s_dr2s, s_err = False, float("nan"), [], f"{type(exc).__name__}: {exc}"
        rows.append(
            {
                "suite": "odebench",
                "algorithm": "SINDy_Poly3",
                "ode_id": ode_id,
                "description": str(system.get("eq_description", ""))[:80],
                "dim": dim,
                "init_idx": init_idx,
                "noise": noise,
                "seed": seed,
                "fit_time_s": time.perf_counter() - ts0,
                "r2_deriv": float(np.mean(s_dr2s)) if s_dr2s else float("nan"),
                "r2_traj": s_r2,
                "r2_zero": max(s_r2, 0.0) if np.isfinite(s_r2) else 0.0,
                "r2_gt_09": int(np.isfinite(s_r2) and s_r2 > 0.9),
                "r2_gt_099": int(np.isfinite(s_r2) and s_r2 > 0.99),
                "integration_ok": int(s_ok),
                "ast_length": 0,
                "equation": "",
                "error": s_err,
            }
        )

    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("odebench_cache"))
    parser.add_argument("--time-limit", type=str, default="1s")
    parser.add_argument("--noises", type=str, default="0.0,0.05", help="Official ODEBench noise levels")
    parser.add_argument("--n-inits", type=int, default=2, help="Number of initial conditions per ODE (official: 2)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--no-baselines", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    extra = load_extra_params()
    time_sec, time_label = parse_time_limit(args.time_limit)
    noises = [float(x) for x in args.noises.split(",") if x.strip()]
    systems = load_odebench_systems(args.cache_dir)
    n_inits = args.n_inits

    if args.smoke:
        systems = systems[:4]
        noises = [0.0, 0.05]
        n_inits = 1

    work = shard_items(
        [(sys_obj, init_i, sig) for sys_obj in systems for init_i in range(n_inits) for sig in noises],
        args.shard,
        args.num_shards,
    )
    print(
        f"[odebench] Running {len(work)} ODE trajectory tasks "
        f"(shard {args.shard}/{args.num_shards}, time={time_label}, n_jobs={args.n_jobs})"
    )

    nested = Parallel(n_jobs=args.n_jobs)(
        delayed(eval_ode_task)(
            sys_obj, init_i, sig, time_sec, time_label, args.seed, extra, not args.no_baselines
        )
        for sys_obj, init_i, sig in work
    )
    records = [row for grp in nested for row in grp]
    save_records(records, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
