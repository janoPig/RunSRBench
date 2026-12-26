"""Prepare a cloned srbench directory with custom RunSRBench methods and patches."""

from __future__ import annotations

import pathlib
import shutil
import sys

HROCH2_METHODS = ("HROCH2_1s", "HROCH2_10s", "HROCH2_1m", "HROCH2_5m")


def copy_methods(methods_src: pathlib.Path, srbench_dir: pathlib.Path) -> None:
    target_dir = srbench_dir / "experiment" / "methods"
    target_dir.mkdir(parents=True, exist_ok=True)
    for src_file in sorted(methods_src.glob("*.py")):
        dst_file = target_dir / src_file.name
        shutil.copy2(src_file, dst_file)
        print(f"Installed SRBench method: {dst_file}")


def patch_collate_blackbox(srbench_dir: pathlib.Path) -> None:
    path = srbench_dir / "postprocessing" / "collate_blackbox_results.py"
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    if "'HROCH2_1s'" in text:
        return

    anchor = "    'HROCH_5m',"
    addition = anchor + "\n" + "\n".join(f"    '{name}'," for name in HROCH2_METHODS)
    if anchor in text:
        text = text.replace(anchor, addition)
        path.write_text(text, encoding="utf-8")
        print(f"Patched symbolic/nongp algorithm lists in {path}")
    else:
        print(f"WARNING: anchor not found in {path}; skipping patch")


def patch_analyze_noise_check(srbench_dir: pathlib.Path) -> None:
    """Fix srbench analyze.py checking noise=0 json instead of target-noise json."""
    path = srbench_dir / "experiment" / "analyze.py"
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    old = (
        "                save_file = (results_path + '/' + dataname + '_' + ml + '_' \n"
        "                             + str(random_state))\n"
        "                # if updated, check if json file exists (required)\n"
        "                if ('updated' in suffix \n"
        "                    or args.SCRIPT.startswith('fix_')):\n"
        "                    if not os.path.exists(save_file+'.json'):\n"
    )
    new = (
        "                save_file = (results_path + '/' + dataname + '_' + ml + '_' \n"
        "                             + str(random_state))\n"
        "                if args.Y_NOISE > 0:\n"
        "                    save_file += '_target-noise'+str(args.Y_NOISE)\n"
        "                if args.X_NOISE > 0:\n"
        "                    save_file += '_feature-noise'+str(args.X_NOISE)\n"
        "                # if updated, check if json file exists (required)\n"
        "                if ('updated' in suffix \n"
        "                    or args.SCRIPT.startswith('fix_')):\n"
        "                    if not os.path.exists(save_file+'.json'):\n"
    )
    if old in text:
        text = text.replace(old, new, 1)
        path.write_text(text, encoding="utf-8")
        print(f"Patched target-noise json check in {path}")


def main() -> int:
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <srbench_dir> <methods_dir>", file=sys.stderr)
        return 2
    srbench_dir = pathlib.Path(sys.argv[1]).resolve()
    methods_dir = pathlib.Path(sys.argv[2]).resolve()
    copy_methods(methods_dir, srbench_dir)
    patch_collate_blackbox(srbench_dir)
    patch_analyze_noise_check(srbench_dir)
    (srbench_dir / "results").mkdir(parents=True, exist_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
