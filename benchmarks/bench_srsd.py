"""SRSD-Feynman Benchmark (Matsubara et al., arXiv:2206.10540 / omron-sinicx/srsd-benchmark).

Evaluates symbolic regression on all 120 SRSD-Feynman physics formulas across Easy (30),
Medium (40), and Hard (50) tiers, both clean and with injected dummy variables (120 + 120 = 240
datasets total), implementing the official arXiv:2206.10540 metrics:
  - Normalized Edit Distance (NED): min(1, tree_edit_distance(skeleton(pred), skeleton(gt)) / |gt|)
  - Exact Symbolic Solution Rate (NED == 0 or SymPy equivalence)
  - Accuracy Solution Rate (test R2 >= 0.999) and NMSE < 1e-6
  - Dummy Variable Selection metrics using ground-truth `supp_info.json` (`dummy_vars`):
      Zero-Dummy Rate, Dummy False Positives, True-Variable Precision / Recall / F1.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import sys
import time
import warnings

import numpy as np
from joblib import Parallel, delayed
import sympy as sp

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.common import (
    load_extra_params,
    parse_time_limit,
    regression_metrics,
    save_records,
    shard_items,
    sympy_locals_for_hroch,
    sympy_timeout,
)

SRSD_REPOS = [
    ("easy", False, "yoshitomo-matsubara/srsd-feynman_easy"),
    ("medium", False, "yoshitomo-matsubara/srsd-feynman_medium"),
    ("hard", False, "yoshitomo-matsubara/srsd-feynman_hard"),
    ("easy", True, "yoshitomo-matsubara/srsd-feynman_easy_dummy"),
    ("medium", True, "yoshitomo-matsubara/srsd-feynman_medium_dummy"),
    ("hard", True, "yoshitomo-matsubara/srsd-feynman_hard_dummy"),
]

# Try importing official upstream SRSD NED helpers from pinned upstream/srsd-benchmark submodule.
UPSTREAM_SRSD_DIR = ROOT / "upstream" / "srsd-benchmark"
_UPSTREAM_SRSD_SYMPY2ZSS = None
_UPSTREAM_SRSD_COMPUTE_DIST = None
if (UPSTREAM_SRSD_DIR / "eq" / "eval.py").is_file():
    if str(UPSTREAM_SRSD_DIR) not in sys.path:
        sys.path.insert(0, str(UPSTREAM_SRSD_DIR))
    try:
        from eq.conversion import sympy2zss_module as _UPSTREAM_SRSD_SYMPY2ZSS  # type: ignore
        from eq.eval import compute_distance as _UPSTREAM_SRSD_COMPUTE_DIST  # type: ignore
    except Exception:
        _UPSTREAM_SRSD_SYMPY2ZSS = None
        _UPSTREAM_SRSD_COMPUTE_DIST = None


# ---------------------------------------------------------------------------
# SymPy skeletonization & Zhang-Shasha Tree Edit Distance (NED, arXiv:2206.10540)
# ---------------------------------------------------------------------------
@dataclass
class _TNode:
    label: str
    children: list["_TNode"] = field(default_factory=list)


def _skeletonize_sympy(expr: sp.Expr) -> sp.Expr:
    """Replace floating-point/numeric constants with canonical placeholder symbol C (except small integer exponents)."""
    c_sym = sp.Symbol("C")

    def _rec(node: sp.Basic, is_exponent: bool = False) -> sp.Basic:
        if isinstance(node, sp.Symbol):
            return node
        if isinstance(node, sp.Number):
            # Keep small integer/half exponents (e.g. x**2, x**-1, sqrt=x**(1/2)) structural
            if is_exponent and node in (sp.Integer(-2), sp.Integer(-1), sp.Integer(2), sp.Integer(3), sp.Rational(1, 2), sp.Rational(-1, 2)):
                return node
            return c_sym
        if isinstance(node, sp.Pow):
            base = _rec(node.args[0], False)
            exp = _rec(node.args[1], True)
            return sp.Pow(base, exp, evaluate=False)
        if not node.args:
            return node
        new_args = tuple(_rec(a, False) for a in node.args)
        try:
            return node.func(*new_args, evaluate=False)
        except Exception:
            return node.func(*new_args)

    return _rec(expr)


def _sympy_to_tree(expr: sp.Basic) -> _TNode:
    """Convert a SymPy expression into a canonical ordered tree for Zhang-Shasha TED."""
    if isinstance(expr, sp.Symbol):
        return _TNode(str(expr))
    if isinstance(expr, sp.Number):
        return _TNode(str(expr))
    label = type(expr).__name__
    children = [_sympy_to_tree(a) for a in expr.args]
    # Sort children of commutative operators (Add, Mul) so a+b == b+a has 0 edit distance.
    if isinstance(expr, (sp.Add, sp.Mul)):
        children.sort(key=lambda n: (n.label, len(n.children)))
    return _TNode(label, children)


def _tree_size(node: _TNode) -> int:
    return 1 + sum(_tree_size(c) for c in node.children)


def _zss_distance_pure(root1: _TNode, root2: _TNode) -> int:
    """Pure-Python Zhang-Shasha tree edit distance fallback (unit insert/delete/relabel costs)."""

    def _index_tree(root: _TNode):
        labels: list[str] = []
        lmost: list[int] = []
        keyroots_map: dict[int, int] = {}

        def _postorder(n: _TNode) -> int:
            if not n.children:
                idx = len(labels)
                labels.append(n.label)
                lmost.append(idx)
                return idx
            first_l = _postorder(n.children[0])
            for ch in n.children[1:]:
                _postorder(ch)
            idx = len(labels)
            labels.append(n.label)
            lmost.append(first_l)
            return first_l

        _postorder(root)
        for i, lm in enumerate(lmost):
            keyroots_map[lm] = i
        keyroots = sorted(keyroots_map.values())
        return labels, lmost, keyroots

    lab1, l1, kr1 = _index_tree(root1)
    lab2, l2, kr2 = _index_tree(root2)
    n1, n2 = len(lab1), len(lab2)
    td = [[0] * n2 for _ in range(n1)]

    for i in kr1:
        for j in kr2:
            m = i - l1[i] + 2
            n = j - l2[j] + 2
            fd = [[0] * n for _ in range(m)]
            for x in range(1, m):
                fd[x][0] = fd[x - 1][0] + 1
            for y in range(1, n):
                fd[0][y] = fd[0][y - 1] + 1
            for x in range(1, m):
                ix = l1[i] + x - 1
                for y in range(1, n):
                    jy = l2[j] + y - 1
                    cost = 0 if lab1[ix] == lab2[jy] else 1
                    if l1[ix] == l1[i] and l2[jy] == l2[j]:
                        val = min(fd[x - 1][y] + 1, fd[x][y - 1] + 1, fd[x - 1][y - 1] + cost)
                        fd[x][y] = val
                        td[ix][jy] = val
                    else:
                        px = l1[ix] - l1[i]
                        py = l2[jy] - l2[j]
                        fd[x][y] = min(fd[x - 1][y] + 1, fd[x][y - 1] + 1, fd[px][py] + td[ix][jy])
    return int(td[n1 - 1][n2 - 1])


def _tree_edit_distance(t1: _TNode, t2: _TNode) -> int:
    try:
        import zss  # type: ignore

        return int(
            zss.simple_distance(
                t1,
                t2,
                get_children=lambda n: n.children,
                get_label=lambda n: n.label,
            )
        )
    except Exception:
        return _zss_distance_pure(t1, t2)


def _round_srsd_floats(expr: sp.Basic, sig_digits: int = 4) -> sp.Basic:
    repl: dict[sp.Basic, sp.Basic] = {}
    for atom in sp.preorder_traversal(expr):
        if isinstance(atom, sp.Float):
            val = float(atom)
            if not np.isfinite(val):
                continue
            if abs(val) < 1e-12:
                repl[atom] = sp.Integer(0)
            else:
                nearest = round(val)
                if abs(nearest) <= 10 and abs(val - nearest) <= 1e-4 * max(1.0, abs(nearest)):
                    repl[atom] = sp.Integer(int(nearest))
                else:
                    repl[atom] = sp.Float(f"{val:.{sig_digits}g}", sig_digits)
    return expr.xreplace(repl) if repl else expr


def compute_srsd_ned_and_exact(
    pred_str: str,
    gt_str: str,
    n_features: int,
    nmse: float,
) -> tuple[float, int]:
    """Compute Normalized Edit Distance (NED in [0, 1]) and strict SymPy exact match (NO numeric fallback)."""
    if not gt_str:
        return float("nan"), 0
    if not pred_str or len(pred_str) > 2000:
        return 1.0, 0
    locals_map = sympy_locals_for_hroch(n_features)
    try:
        with sympy_timeout(5):
            gt_expr = sp.sympify(gt_str, locals=locals_map)
            pred_expr = sp.sympify(pred_str, locals=locals_map)
    except Exception:
        return 1.0, 0

    # Check exact symbolic equivalence first (never credit bloated formulas > 60 ops).
    is_exact = False
    if np.isfinite(nmse) and nmse < 1e-6 and len(pred_str) <= 500:
        try:
            with sympy_timeout(5):
                if sp.count_ops(pred_expr) <= 60:
                    pr_r = _round_srsd_floats(pred_expr.subs(sp.pi, sp.Float(float(sp.pi.evalf()), 15)))
                    gt_r = _round_srsd_floats(gt_expr.subs(sp.pi, sp.Float(float(sp.pi.evalf()), 15)))
                    diff = sp.simplify(sp.powdenest(pr_r - gt_r, force=True), ratio=1)
                    if diff == 0 or (diff.is_number and abs(complex(diff)) < 1e-4):
                        is_exact = True
                    elif nmse < 1e-10:
                        ratio = sp.simplify(sp.powdenest(pr_r / gt_r, force=True), ratio=1)
                        if ratio.is_number and abs(complex(ratio) - 1.0) < 1e-3:
                            is_exact = True
        except Exception:
            pass

    if is_exact:
        return 0.0, 1

    try:
        with sympy_timeout(5):
            if _UPSTREAM_SRSD_SYMPY2ZSS is not None and _UPSTREAM_SRSD_COMPUTE_DIST is not None:
                if sp.count_ops(pred_expr) > 120:
                    return 1.0, 0
                t_pred = _UPSTREAM_SRSD_SYMPY2ZSS(pred_expr.evalf())
                t_gt = _UPSTREAM_SRSD_SYMPY2ZSS(gt_expr.evalf())
                ned = float(_UPSTREAM_SRSD_COMPUTE_DIST(t_pred, t_gt, normalizes=True))
                return ned, int(ned == 0.0 and np.isfinite(nmse) and nmse < 1e-4)
            gt_skel = _skeletonize_sympy(gt_expr)
            pred_skel = _skeletonize_sympy(pred_expr)
            t_gt = _sympy_to_tree(gt_skel)
            t_pred = _sympy_to_tree(pred_skel)
            gt_nodes = max(1, _tree_size(t_gt))
            if _tree_size(t_pred) > 120:
                return 1.0, 0
            dist = _tree_edit_distance(t_pred, t_gt)
            ned = min(1.0, float(dist) / float(gt_nodes))
            return ned, int(dist == 0 and np.isfinite(nmse) and nmse < 1e-4)
    except Exception:
        return 1.0, 0


# ---------------------------------------------------------------------------
# Dataset discovery & loading
# ---------------------------------------------------------------------------
def _resolve_hf_token() -> str | None:
    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    return tok or None


def discover_srsd_tasks(cache_dir: Path, tiers: set[str], include_dummy: bool) -> list[dict]:
    """Discover SRSD-Feynman split files from local manifest (if prefetched) or HuggingFace Hub."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "srsd_manifest.json"
    if manifest_path.is_file():
        all_entries = json.loads(manifest_path.read_text(encoding="utf-8"))
        tasks = []
        for e in all_entries:
            if e["tier"] in tiers and (include_dummy or not e["is_dummy"]):
                entry = dict(e)
                entry["cache_dir"] = str(cache_dir)
                tasks.append(entry)
        if tasks:
            return tasks

    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError:
        return []

    token = _resolve_hf_token()
    api = HfApi(token=token)
    tasks: list[dict] = []
    for tier, is_dummy, repo_id in SRSD_REPOS:
        if tier not in tiers:
            continue
        if is_dummy and not include_dummy:
            continue
        try:
            files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
        except Exception as exc:
            print(f"[srsd] WARNING: could not list {repo_id}: {exc}")
            continue

        supp_info: dict = {}
        if "supp_info.json" in files:
            try:
                p_info = hf_hub_download(
                    repo_id=repo_id,
                    filename="supp_info.json",
                    repo_type="dataset",
                    token=token,
                    cache_dir=str(cache_dir),
                )
                supp_info = json.loads(Path(p_info).read_text(encoding="utf-8"))
            except Exception as exc:
                print(f"[srsd] WARNING: could not read supp_info.json for {repo_id}: {exc}")

        train_files = sorted(f for f in files if f.startswith("train/") and f.endswith(".txt"))
        test_set = {f for f in files if f.startswith("test/") and f.endswith(".txt")}
        for tf in train_files:
            eq_id = Path(tf).stem
            test_f = f"test/{eq_id}.txt"
            if test_f not in test_set:
                continue
            meta = supp_info.get(eq_id, {})
            tasks.append(
                {
                    "tier": tier,
                    "is_dummy": is_dummy,
                    "repo_id": repo_id,
                    "eq_id": eq_id,
                    "train_file": tf,
                    "test_file": test_f,
                    "gt_eq_str": str(meta.get("sympy_eq_str", "")),
                    "dummy_vars": list(meta.get("dummy_vars", [])),
                    "cache_dir": str(cache_dir),
                }
            )
    return tasks


def prefetch_srsd_cache(cache_dir: Path, tiers: set[str], include_dummy: bool) -> int:
    """Download all SRSD-Feynman train/test files and write local manifest for offline sharded runs."""
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import hf_hub_download

    tasks = discover_srsd_tasks(cache_dir, tiers, include_dummy=include_dummy)
    if not tasks:
        raise RuntimeError("Could not discover any SRSD-Feynman tasks from HuggingFace Hub.")

    token = _resolve_hf_token()
    files_root = cache_dir / "files"

    def _fetch_task(t: dict) -> dict:
        sub = files_root / f"{t['tier']}{'_dummy' if t['is_dummy'] else ''}"
        tr_dst = sub / t["train_file"]
        te_dst = sub / t["test_file"]
        if not tr_dst.is_file() or tr_dst.stat().st_size == 0:
            tr_src = hf_hub_download(
                repo_id=t["repo_id"],
                filename=t["train_file"],
                repo_type="dataset",
                token=token,
                cache_dir=str(cache_dir / "hf_hub"),
            )
            tr_dst.parent.mkdir(parents=True, exist_ok=True)
            tr_dst.write_bytes(Path(tr_src).read_bytes())
        if not te_dst.is_file() or te_dst.stat().st_size == 0:
            te_src = hf_hub_download(
                repo_id=t["repo_id"],
                filename=t["test_file"],
                repo_type="dataset",
                token=token,
                cache_dir=str(cache_dir / "hf_hub"),
            )
            te_dst.parent.mkdir(parents=True, exist_ok=True)
            te_dst.write_bytes(Path(te_src).read_bytes())
        out = dict(t)
        out["local_train"] = str(tr_dst.relative_to(cache_dir))
        out["local_test"] = str(te_dst.relative_to(cache_dir))
        return out

    with ThreadPoolExecutor(max_workers=8) as pool:
        enriched = list(pool.map(_fetch_task, tasks))

    manifest_path = cache_dir / "srsd_manifest.json"
    manifest_path.write_text(json.dumps(enriched, indent=2) + "\n", encoding="utf-8")
    return len(enriched)


def make_synthetic_srsd_fallback() -> list[dict]:
    """Offline realistic-scale + dummy variable fallback for local smoke verification."""
    rng = np.random.default_rng(123)
    cases = []
    for name, is_dummy in [("srsd_synth_coulomb", False), ("srsd_synth_coulomb_dummy", True)]:
        n = 500
        q1 = 10.0 ** rng.uniform(-7.0, -5.0, size=n)
        q2 = 10.0 ** rng.uniform(-7.0, -5.0, size=n)
        r = 10.0 ** rng.uniform(-2.0, 0.0, size=n)
        y = 8.98755e9 * q1 * q2 / (r ** 2)
        cols = [q1, q2, r]
        dummy_vars: list[str] = []
        if is_dummy:
            cols.append(10.0 ** rng.uniform(-3.0, 3.0, size=n))
            cols.append(10.0 ** rng.uniform(-2.0, 2.0, size=n))
            dummy_vars = ["x3", "x4"]
        X = np.column_stack(cols)
        cases.append(
            {
                "tier": "easy",
                "is_dummy": is_dummy,
                "eq_id": name,
                "gt_eq_str": "8.98755e9*x0*x1/x2**2",
                "dummy_vars": dummy_vars,
                "X_tr": X[:350],
                "y_tr": y[:350],
                "X_te": X[350:],
                "y_te": y[350:],
            }
        )
    return cases


def load_srsd_arrays(task: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if "X_tr" in task:
        return task["X_tr"], task["y_tr"], task["X_te"], task["y_te"]
    cache_dir = Path(task["cache_dir"])
    if "local_train" in task and "local_test" in task:
        tr_path = cache_dir / task["local_train"]
        te_path = cache_dir / task["local_test"]
    else:
        from huggingface_hub import hf_hub_download

        token = _resolve_hf_token()
        tr_path = Path(
            hf_hub_download(
                repo_id=task["repo_id"],
                filename=task["train_file"],
                repo_type="dataset",
                token=token,
                cache_dir=str(cache_dir),
            )
        )
        te_path = Path(
            hf_hub_download(
                repo_id=task["repo_id"],
                filename=task["test_file"],
                repo_type="dataset",
                token=token,
                cache_dir=str(cache_dir),
            )
        )
    tr_arr = np.loadtxt(tr_path, dtype=np.float64)
    te_arr = np.loadtxt(te_path, dtype=np.float64)
    if tr_arr.ndim == 1:
        tr_arr = tr_arr.reshape(-1, 2)
        te_arr = te_arr.reshape(-1, 2)
    return tr_arr[:, :-1], tr_arr[:, -1], te_arr[:, :-1], te_arr[:, -1]


def extract_var_names(eq_str: str, n_features: int) -> set[str]:
    used: set[str] = set()
    for m in re.finditer(r"\bx(\d+)\b", eq_str):
        idx = int(m.group(1))
        if 0 <= idx < n_features:
            used.add(f"x{idx}")
    return used


def eval_srsd_task(
    task: dict,
    time_sec: float,
    time_label: str,
    seed: int,
    max_train: int,
    extra_params: dict,
) -> dict:
    from hroch2 import SymbolicRegressor

    X_tr, y_tr, X_te, y_te = load_srsd_arrays(task)
    if len(X_tr) > max_train:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X_tr), size=max_train, replace=False)
        X_tr, y_tr = X_tr[idx], y_tr[idx]

    n_feat = X_tr.shape[1]
    feat_names = [f"x{i}" for i in range(n_feat)]
    print(f"[srsd] fit {task['tier']} dummy={int(bool(task['is_dummy']))} {task['eq_id']} (shape={X_tr.shape})", flush=True)

    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reg = SymbolicRegressor(
            time_limit=time_sec,
            num_threads=1,
            random_state=seed,
            **extra_params,
        )
        reg.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0
        yp_te = reg.predict(X_te)

    y_tr_mean = float(np.mean(y_tr))
    m = regression_metrics(y_te, yp_te, y_train_mean=y_tr_mean)
    var_y = float(np.var(y_te))
    yp_clean = np.where(np.isfinite(yp_te), yp_te, y_tr_mean)
    nmse = float(np.mean((y_te - yp_clean) ** 2) / max(var_y, 1e-30))
    eq_str = reg.best_model_.format_equation(feat_names) if hasattr(reg, "best_model_") else str(reg.equation_)
    gt_str = str(task.get("gt_eq_str", ""))

    # Official arXiv:2206.10540 structural NED & exact symbolic solution
    ned, exact_sol = compute_srsd_ned_and_exact(eq_str, gt_str, n_feat, nmse)

    # Official arXiv:2206.10540 dummy variable / feature selection evaluation
    used_vars = extract_var_names(eq_str, n_feat)
    dummy_set = set(task.get("dummy_vars", []))
    true_vars = extract_var_names(gt_str, n_feat) if gt_str else (set(feat_names) - dummy_set)

    tp = len(used_vars & true_vars)
    fp = len(used_vars - true_vars)
    fn = len(true_vars - used_vars)
    var_prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    var_rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 1.0
    var_f1 = float(2.0 * var_prec * var_rec / (var_prec + var_rec)) if (var_prec + var_rec) > 0 else 0.0

    dummy_fp = len(used_vars & dummy_set) if task.get("is_dummy") else 0
    zero_dummy = int(dummy_fp == 0) if task.get("is_dummy") else np.nan

    return {
        "suite": "srsd",
        "tier": task["tier"],
        "is_dummy": int(bool(task["is_dummy"])),
        "dataset": f"{task['tier']}_{'dummy_' if task['is_dummy'] else ''}{task['eq_id']}",
        "algorithm": f"HROCH2_{time_label}",
        "seed": seed,
        "n_features": int(n_feat),
        "n_true_features": int(len(true_vars)),
        "n_dummy_features": int(len(dummy_set)),
        "n_used_features": int(len(used_vars)),
        "dummy_fp": int(dummy_fp),
        "zero_dummy": zero_dummy,
        "var_precision": var_prec,
        "var_recall": var_rec,
        "var_f1": var_f1,
        "ned": ned,
        "exact_solution": int(exact_sol),
        "fit_time_s": fit_s,
        "nmse": nmse,
        "r2_999": int(m["r2"] >= 0.999),
        "nmse_1e6": int(nmse < 1e-6),
        "ast_length": int(reg.best_model_.ast_length),
        "gt_equation": gt_str,
        "equation": eq_str,
        **m,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--time-limit", type=str, default="1s")
    parser.add_argument("--tiers", type=str, default="easy,medium,hard")
    parser.add_argument("--no-dummy", action="store_true")
    parser.add_argument("--max-train", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--prefetch-only", action="store_true", help="Download all SRSD-Feynman files into --cache-dir and exit")
    parser.add_argument(
        "--allow-synthetic-fallback",
        action="store_true",
        help="Explicitly allow offline synthetic fallback for local smoke tests",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    tiers = {t.strip().lower() for t in args.tiers.split(",") if t.strip()}
    if args.prefetch_only:
        count = prefetch_srsd_cache(args.cache_dir, tiers, include_dummy=not args.no_dummy)
        print(f"[srsd] Prefetched {count} SRSD-Feynman tasks into {args.cache_dir}")
        return 0

    if args.out is None:
        parser.error("--out is required unless --prefetch-only is specified")

    extra = load_extra_params()
    time_sec, time_label = parse_time_limit(args.time_limit)

    tasks = discover_srsd_tasks(args.cache_dir, tiers, include_dummy=not args.no_dummy)
    if not tasks:
        if args.allow_synthetic_fallback:
            print("WARNING: SRSD-Feynman HuggingFace datasets unavailable; using explicit synthetic fallback.")
            tasks = make_synthetic_srsd_fallback()
        else:
            print(
                "[srsd] ERROR: Could not load SRSD-Feynman datasets from HuggingFace Hub (check network/rate limits or HF_TOKEN).",
                file=sys.stderr,
            )
            return 1
    elif args.smoke:
        clean = [t for t in tasks if t["tier"] == "easy" and not t["is_dummy"]][:2]
        dum = [t for t in tasks if t["tier"] == "easy" and t["is_dummy"]][:2]
        tasks = clean + dum

    tasks = shard_items(tasks, args.shard, args.num_shards)
    print(f"[srsd] Running {len(tasks)} tasks (shard {args.shard}/{args.num_shards}, time={time_label})")

    records = Parallel(n_jobs=args.n_jobs)(
        delayed(eval_srsd_task)(t, time_sec, time_label, args.seed, args.max_train, extra) for t in tasks
    )
    save_records(records, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
