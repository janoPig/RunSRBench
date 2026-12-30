"""Shared utilities for RunSRBench multi-domain benchmarks."""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import re
import signal
import threading
import time
from typing import TYPE_CHECKING, Any, Sequence
import urllib.request

if TYPE_CHECKING:
    import numpy as np


def sympy_locals_for_hroch(n_features: int) -> dict[str, Any]:
    """Build SymPy locals mapping all hroch2 operator names to canonical SymPy expressions."""
    import sympy as sp

    loc: dict[str, Any] = {f"x{i}": sp.Symbol(f"x{i}", real=True) for i in range(n_features)}
    loc.update(
        {
            "square": lambda a: a ** 2,
            "sq": lambda a: a ** 2,
            "sq2": lambda a: a ** 2,
            "cube": lambda a: a ** 3,
            "cbrt": lambda a: sp.cbrt(a),
            "pow": sp.Pow,
            "powabs": lambda a, b: sp.Pow(sp.Abs(a), b),
            "inv": lambda a: -a,
            "minv": lambda a: sp.Integer(1) / a,
            "aq": lambda a, b: a / sp.sqrt(1 + b ** 2),
            "pdiv": lambda a, b: a / b,
            "plog": lambda a: sp.log(sp.Abs(a)),
            "psqrt": lambda a: sp.sqrt(sp.Abs(a)),
            "abs": sp.Abs,
            "max": sp.Max,
            "min": sp.Min,
            "floor": sp.floor,
            "ceil": sp.ceiling,
            "lt": lambda a, b: sp.Piecewise((sp.Integer(1), a < b), (sp.Integer(0), True)),
            "gt": lambda a, b: sp.Piecewise((sp.Integer(1), a > b), (sp.Integer(0), True)),
            "lte": lambda a, b: sp.Piecewise((sp.Integer(1), a <= b), (sp.Integer(0), True)),
            "gte": lambda a, b: sp.Piecewise((sp.Integer(1), a >= b), (sp.Integer(0), True)),
            "f_and": lambda a, b: a * b,
            "f_or": lambda a, b: a + b - a * b,
            "f_xor": lambda a, b: a + b - sp.Integer(2) * a * b,
            "f_impl": lambda a, b: sp.Integer(1) - a + a * b,
            "f_not": lambda a: sp.Integer(1) - a,
            "f_nand": lambda a, b: sp.Integer(1) - a * b,
            "f_nor": lambda a, b: sp.Integer(1) - a - b + a * b,
            "f_nxor": lambda a, b: sp.Integer(1) - a - b + sp.Integer(2) * a * b,
            "f_nimpl": lambda a, b: a * (sp.Integer(1) - b),
            "arcsin": sp.asin,
            "arccos": sp.acos,
            "arctan": sp.atan,
            "atan": sp.atan,
            "asin": sp.asin,
            "acos": sp.acos,
            "ln": sp.log,
            "log10": lambda a: sp.log(a, 10),
            "log2": lambda a: sp.log(a, 2),
            "sigmoid": lambda a: 1 / (1 + sp.exp(-a)),
            "gauss": lambda a: sp.exp(-(a ** 2)),
            "softplus": lambda a: sp.log(1 + sp.exp(a)),
        }
    )
    return loc


def parse_time_limit(spec: str | float | int) -> tuple[float, str]:
    """Parse flexible time spec ('1s', '10', '0.5s', '1m', '5m', '1h') -> (seconds, canonical_label)."""
    s = str(spec).strip().lower()
    m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*(ms|s|sec|secs|m|min|mins|h|hr|hrs)?", s)
    if not m:
        raise ValueError(f"Invalid time_limit '{spec}'. Use e.g. '1s', '10s', '1m', '5m', or seconds like '2.5'.")
    val = float(m.group(1))
    unit = m.group(2) or "s"
    if unit == "ms":
        seconds = val / 1000.0
    elif unit in ("s", "sec", "secs"):
        seconds = val
    elif unit in ("m", "min", "mins"):
        seconds = val * 60.0
    else:
        seconds = val * 3600.0
    if seconds <= 0.0:
        raise ValueError(f"time_limit must be > 0, got {spec}")

    # Canonical compact label for method names (e.g. 1s, 10s, 1m, 5m, 0.5s).
    if seconds >= 3600.0 and abs(seconds % 3600.0) < 1e-9:
        label = f"{int(round(seconds / 3600.0))}h"
    elif seconds >= 60.0 and abs(seconds % 60.0) < 1e-9:
        label = f"{int(round(seconds / 60.0))}m"
    elif abs(seconds - round(seconds)) < 1e-9:
        label = f"{int(round(seconds))}s"
    else:
        label = f"{seconds:g}s"
    return seconds, label


def load_extra_params() -> dict[str, Any]:
    raw = os.environ.get("HROCH2_PARAMS_JSON", "").strip()
    if not raw:
        return {}
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("HROCH2_PARAMS_JSON must decode to a JSON object")
    return parsed


def shard_items(items: Sequence[Any], shard: int, num_shards: int) -> list[Any]:
    if num_shards <= 1:
        return list(items)
    if shard < 0 or shard >= num_shards:
        raise ValueError(f"Invalid shard {shard} for num_shards={num_shards}")
    return [item for idx, item in enumerate(items) if idx % num_shards == shard]


def safe_download(url: str, dst: Path, force: bool = False, timeout: int = 60) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0 and not force:
        return dst
    req = urllib.request.Request(url, headers={"User-Agent": "RunSRBench/2.0"})
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            dst.write_bytes(data)
            return dst
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to download {url}: {last_err}")


def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    y_train_mean: float | None = None,
) -> dict[str, float]:
    """Compute regression metrics without test-target leakage.

    Non-finite predictions are NEVER replaced with `mean(y_true)`. If `y_train_mean` is
    provided, non-finite predictions fall back to that train-only constant (while recording
    `nonfinite_preds > 0` for audit visibility). Otherwise, any non-finite prediction yields
    `r2=nan`, `r2_zero=0.0`, and `inf` error metrics.
    """
    import numpy as np
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp_raw = np.asarray(y_pred, dtype=np.float64).ravel()
    finite_mask = np.isfinite(yp_raw)
    nonfinite_preds = int(np.sum(~finite_mask))

    if nonfinite_preds > 0:
        if y_train_mean is not None and math.isfinite(float(y_train_mean)):
            yp = np.where(finite_mask, yp_raw, float(y_train_mean))
        else:
            return {
                "r2": float("nan"),
                "r2_zero": 0.0,
                "rmse": float("inf"),
                "mae": float("inf"),
                "mare": float("inf"),
                "max_error": float("inf"),
                "nonfinite_preds": nonfinite_preds,
            }
    else:
        yp = yp_raw

    mse = float(mean_squared_error(yt, yp))
    rmse = float(math.sqrt(max(mse, 0.0)))
    mae = float(mean_absolute_error(yt, yp))
    r2 = float(r2_score(yt, yp))
    max_err = float(np.max(np.abs(yt - yp)))
    denom = np.maximum(np.abs(yt), 1e-12)
    mare = float(np.mean(np.abs(yt - yp) / denom))
    return {
        "r2": r2,
        "r2_zero": max(0.0, r2) if math.isfinite(r2) else 0.0,
        "rmse": rmse,
        "mae": mae,
        "mare": mare,
        "max_error": max_err,
        "nonfinite_preds": nonfinite_preds,
    }


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: np.ndarray | None,
    classes: np.ndarray,
) -> dict[str, float]:
    import numpy as np
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        brier_score_loss,
        f1_score,
        log_loss,
        roc_auc_score,
    )

    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    n_classes = len(classes)

    out: dict[str, float] = {
        "accuracy": float(accuracy_score(yt, yp)),
        "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
        "f1_macro": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "auroc": float("nan"),
        "auprc": float("nan"),
        "log_loss": float("nan"),
        "brier": float("nan"),
    }
    if proba is None:
        return out

    p = np.asarray(proba, dtype=np.float64)
    p = np.where(np.isfinite(p), p, 1.0 / max(n_classes, 1))
    p = np.clip(p, 1e-15, 1.0 - 1e-15)
    if p.ndim == 2:
        row_sum = p.sum(axis=1, keepdims=True)
        p = np.where(row_sum > 0.0, p / row_sum, 1.0 / n_classes)

    try:
        out["log_loss"] = float(log_loss(yt, p, labels=classes))
    except Exception:
        pass

    if n_classes == 2 and p.ndim == 2 and p.shape[1] == 2:
        y_bin = (yt == classes[1]).astype(int)
        if len(np.unique(y_bin)) == 2:
            try:
                out["auroc"] = float(roc_auc_score(y_bin, p[:, 1]))
            except Exception:
                pass
            try:
                out["auprc"] = float(average_precision_score(y_bin, p[:, 1]))
            except Exception:
                pass
            try:
                out["brier"] = float(brier_score_loss(y_bin, p[:, 1]))
            except Exception:
                pass
    elif n_classes > 2 and p.ndim == 2 and p.shape[1] == n_classes:
        try:
            out["auroc"] = float(roc_auc_score(yt, p, multi_class="ovr", average="macro", labels=classes))
        except Exception:
            pass
    return out


def harrell_c_index(time_arr: np.ndarray, event_arr: np.ndarray, risk_arr: np.ndarray) -> float:
    """Compute Harrell's concordance index (higher risk => shorter survival time)."""
    import numpy as np

    t = np.asarray(time_arr, dtype=np.float64).ravel()
    e = np.asarray(event_arr, dtype=np.float64).ravel() > 0.5
    r = np.asarray(risk_arr, dtype=np.float64).ravel()
    r = np.where(np.isfinite(r), r, 0.0)

    n = len(t)
    concordant = 0.0
    comparable = 0.0
    for i in range(n):
        if not e[i]:
            continue
        ti = t[i]
        ri = r[i]
        mask = t > ti
        if not np.any(mask):
            continue
        rj = r[mask]
        comparable += float(len(rj))
        concordant += float(np.sum(ri > rj)) + 0.5 * float(np.sum(ri == rj))
    if comparable <= 0.0:
        return 0.5
    return float(concordant / comparable)


@contextmanager
def sympy_timeout(seconds: int = 5):
    """Bound expensive SymPy simplify calls with SIGALRM on Unix worker main threads."""
    if not hasattr(signal, "SIGALRM") or threading.current_thread() is not threading.main_thread() or seconds <= 0:
        yield
        return

    def _handler(signum, frame):
        raise TimeoutError(f"SymPy operation exceeded {seconds}s timeout")

    prev_handler = signal.signal(signal.SIGALRM, _handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev_handler)


def load_target_meta() -> dict[str, str]:
    """Load exact target regressor repository/ref/SHA recorded by `scripts/install_target_repo.sh`."""
    import sys

    env_sha = os.environ.get("HROCH2_TARGET_COMMIT", "").strip()
    env_ref = os.environ.get("HROCH2_TARGET_REF", "").strip()
    # Use sys.prefix (NOT sys.executable.resolve()) so Linux venv symlinks resolve inside the venv root.
    candidates = [
        Path(sys.prefix) / "target_meta.json",
        Path(sys.executable).parent.parent / "target_meta.json",
    ]
    for meta_path in candidates:
        if meta_path.exists():
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return {
                        "target_commit": str(data.get("target_commit", env_sha) or env_sha),
                        "target_ref": str(data.get("target_ref", env_ref) or env_ref),
                    }
            except Exception:
                pass
    if env_sha or env_ref:
        return {"target_commit": env_sha, "target_ref": env_ref}
    return {}


def save_records(records: list[dict[str, Any]], out_path: Path) -> None:
    import pandas as pd

    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = load_target_meta()
    if meta:
        for rec in records:
            if "target_commit" not in rec and meta.get("target_commit"):
                rec["target_commit"] = meta["target_commit"]
            if "target_ref" not in rec and meta.get("target_ref"):
                rec["target_ref"] = meta["target_ref"]
    df = pd.DataFrame.from_records(records)
    if out_path.suffix == ".feather":
        df.to_feather(out_path)
    elif out_path.suffix == ".json":
        out_path.write_text(json.dumps(records, indent=2, default=str) + "\n", encoding="utf-8")
    else:
        df.to_csv(out_path, index=False)
    print(f"Saved {len(records)} rows -> {out_path}")


def md_table(headers: list[str], rows: list[list[str]], align: list[str] | None = None) -> str:
    if align is None:
        align = ["---"] * len(headers)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(align) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def fmt_num(val: Any, digits: int = 4) -> str:
    import pandas as pd

    if val is None or pd.isna(val):
        return "-"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not math.isfinite(f):
        return "-"
    return f"{f:.{digits}f}"
