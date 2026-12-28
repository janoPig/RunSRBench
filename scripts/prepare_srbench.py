"""Prepare a cloned srbench directory with dynamically parameterized RunSRBench methods and patches."""

from __future__ import annotations

import argparse
import pathlib
import re
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.common import parse_time_limit


def resolve_method_spec(regressor: str, time_limit: str | None) -> tuple[str, str, float | None]:
    """Return (base_regressor, full_method_name, seconds_or_none).

    Supports both:
      - regressor='HROCH2', time_limit='10s'   -> ('HROCH2', 'HROCH2_10s', 10.0)
      - regressor='HROCH2_10s', time_limit=''  -> ('HROCH2', 'HROCH2_10s', 10.0)
      - regressor='RILS-ROLS_1MOPS', time_limit='' -> ('RILS-ROLS', 'RILS-ROLS_1MOPS', None)
    """
    reg = regressor.strip()
    tl = (time_limit or "").strip()
    if "_" in reg and not tl:
        base, suffix = reg.rsplit("_", 1)
        try:
            sec, label = parse_time_limit(suffix)
            return base, f"{base}_{label}", sec
        except ValueError:
            return base, reg, None

    if tl:
        sec, label = parse_time_limit(tl)
        base = reg.split("_", 1)[0] if reg.startswith(("HROCH2_", "HROCH_", "RILS-ROLS_")) else reg
        return base, f"{base}_{label}", sec

    return reg, reg, None


def sanitize_identifier(name: str) -> str:
    ident = re.sub(r"[^0-9A-Za-z_]", "_", name)
    if ident and ident[0].isdigit():
        ident = "_" + ident
    return ident or "HROCH2"


def install_methods(
    methods_src: pathlib.Path,
    srbench_dir: pathlib.Path,
    regressor: str,
    time_limit: str | None,
) -> str:
    target_dir = srbench_dir / "experiment" / "methods"
    target_dir.mkdir(parents=True, exist_ok=True)

    base_reg, method_name, seconds = resolve_method_spec(regressor, time_limit)

    # Copy any standalone non-template python methods if present.
    for src_file in sorted(methods_src.glob("*.py")):
        if src_file.name == "HROCH2.py":
            continue
        dst_file = target_dir / src_file.name
        shutil.copy2(src_file, dst_file)
        print(f"Installed SRBench method: {dst_file}")

    # Dynamically materialize HROCH2_<time_label>.py from single template methods/HROCH2.py.
    template_path = methods_src / "HROCH2.py"
    if base_reg == "HROCH2" and template_path.is_file():
        sec_val = seconds if seconds is not None else 1.0
        class_ident = sanitize_identifier(method_name)
        rendered = (
            template_path.read_text(encoding="utf-8")
            .replace("__METHOD_CLASS__", class_ident)
            .replace("__TIME_LIMIT__", repr(float(sec_val)))
        )
        dst_file = target_dir / f"{method_name}.py"
        dst_file.write_text(rendered, encoding="utf-8")
        print(f"Generated parameterized SRBench method: {dst_file} (time_limit={sec_val}s)")

    return method_name


def patch_collate_blackbox(srbench_dir: pathlib.Path, extra_methods: list[str]) -> None:
    path = srbench_dir / "postprocessing" / "collate_blackbox_results.py"
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    anchor = "    'HROCH_5m',"
    if anchor not in text:
        print(f"WARNING: anchor not found in {path}; skipping patch")
        return

    to_add = [m for m in extra_methods if f"'{m}'" not in text]
    if not to_add:
        return

    addition = anchor + "\n" + "\n".join(f"    '{name}'," for name in to_add)
    text = text.replace(anchor, addition)
    path.write_text(text, encoding="utf-8")
    print(f"Patched symbolic/nongp algorithm lists in {path} with {to_add}")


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


def patch_analyze_local_runner(srbench_dir: pathlib.Path) -> None:
    """Use sys.executable and propagate non-zero exit codes in analyze.py --local."""
    path = srbench_dir / "experiment" / "analyze.py"
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    changed = False

    old_cmd = "                all_commands.append('python {SCRIPT}.py '\n"
    new_cmd = "                all_commands.append(sys.executable + ' {SCRIPT}.py '\n"
    if old_cmd in text:
        text = text.replace(old_cmd, new_cmd, 1)
        changed = True

    old_local = (
        "    if args.LOCAL:\n"
        "        # run locally  \n"
        "        Parallel(n_jobs=args.N_JOBS)(delayed(os.system)(run_cmd)\n"
        "                                 for run_cmd in all_commands)\n"
    )
    new_local = (
        "    if args.LOCAL:\n"
        "        # run locally, log failures, and fail only if all commands failed\n"
        "        rc_list = Parallel(n_jobs=args.N_JOBS)(delayed(os.system)(run_cmd)\n"
        "                                 for run_cmd in all_commands)\n"
        "        failed = [(cmd, rc) for cmd, rc in zip(all_commands, rc_list) if rc != 0]\n"
        "        if failed:\n"
        "            print(f'WARNING: {len(failed)}/{len(all_commands)} commands failed')\n"
        "            for cmd, rc in failed[:5]:\n"
        "                print(f'  rc={rc}: {cmd}')\n"
        "            if len(all_commands) > 0 and len(failed) == len(all_commands):\n"
        "                sys.exit(1)\n"
    )
    if old_local in text:
        text = text.replace(old_local, new_local, 1)
        changed = True

    if changed:
        path.write_text(text, encoding="utf-8")
        print(f"Patched --local runner (sys.executable + exit code check) in {path}")


def patch_assess_alarm_cleanup(srbench_dir: pathlib.Path) -> None:
    """Cancel SIGALRM in a finally block in assess_symbolic_model.py so save/shutdown never dies with Alarm clock."""
    path = srbench_dir / "experiment" / "assess_symbolic_model.py"
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    if "signal.alarm(0)" in text:
        return
    old = (
        "        if 'symbolic_fraction_is_constant' not in r.keys():\n"
        "            r['symbolic_fraction_is_constant'] = False\n"
        "\n"
        "    print(json.dumps(r, indent=4))\n"
        "\n"
        "    save(r, json_file)\n"
    )
    new = (
        "        if 'symbolic_fraction_is_constant' not in r.keys():\n"
        "            r['symbolic_fraction_is_constant'] = False\n"
        "    finally:\n"
        "        signal.alarm(0)\n"
        "\n"
        "    print(json.dumps(r, indent=4))\n"
        "\n"
        "    save(r, json_file)\n"
    )
    if old in text:
        text = text.replace(old, new, 1)
        path.write_text(text, encoding="utf-8")
        print(f"Patched SIGALRM cleanup in {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("srbench_dir", type=pathlib.Path, nargs="?")
    parser.add_argument("methods_dir", type=pathlib.Path, nargs="?")
    parser.add_argument("--regressor", type=str, default="HROCH2")
    parser.add_argument("--time-limit", type=str, default="1s")
    parser.add_argument("--print-method-name", action="store_true", help="Only print resolved <REG>_<time> name and exit")
    args = parser.parse_args()

    _, method_name, _ = resolve_method_spec(args.regressor, args.time_limit)
    if args.print_method_name:
        print(method_name)
        return 0

    if args.srbench_dir is None or args.methods_dir is None:
        parser.error("srbench_dir and methods_dir are required unless --print-method-name is set")

    srbench_dir = args.srbench_dir.resolve()
    methods_dir = args.methods_dir.resolve()
    installed_name = install_methods(methods_dir, srbench_dir, args.regressor, args.time_limit)

    defaults = ["HROCH2_1s", "HROCH2_10s", "HROCH2_1m", "HROCH2_5m"]
    if installed_name not in defaults and installed_name.startswith("HROCH2"):
        defaults.append(installed_name)
    patch_collate_blackbox(srbench_dir, defaults)
    patch_analyze_noise_check(srbench_dir)
    patch_analyze_local_runner(srbench_dir)
    patch_assess_alarm_cleanup(srbench_dir)
    (srbench_dir / "results").mkdir(parents=True, exist_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
