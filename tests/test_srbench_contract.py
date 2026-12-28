"""Contract tests for SRBench 2021 upstream submodule and documented patches in scripts/prepare_srbench.py."""

from __future__ import annotations

from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.prepare_srbench import (
    install_methods,
    patch_analyze_local_runner,
    patch_analyze_noise_check,
    patch_assess_alarm_cleanup,
    patch_collate_blackbox,
    resolve_method_spec,
)

UPSTREAM_SRBENCH = ROOT / "upstream" / "srbench"


def test_upstream_srbench_submodule_files_present():
    assert (UPSTREAM_SRBENCH / "experiment" / "analyze.py").is_file()
    assert (UPSTREAM_SRBENCH / "experiment" / "evaluate_model.py").is_file()
    assert (UPSTREAM_SRBENCH / "experiment" / "assess_symbolic_model.py").is_file()
    assert (UPSTREAM_SRBENCH / "postprocessing" / "collate_blackbox_results.py").is_file()


def test_resolve_method_spec():
    assert resolve_method_spec("HROCH2", "10s") == ("HROCH2", "HROCH2_10s", 10.0)
    assert resolve_method_spec("HROCH2", "1m") == ("HROCH2", "HROCH2_1m", 60.0)
    assert resolve_method_spec("HROCH2_5s", "") == ("HROCH2", "HROCH2_5s", 5.0)
    assert resolve_method_spec("RILS-ROLS_1MOPS", "") == ("RILS-ROLS", "RILS-ROLS_1MOPS", None)


def test_documented_patches_apply_cleanly_to_pinned_upstream(tmp_path: Path):
    # Stage only the minimal upstream files into tmp_path so we never mutate the submodule checkout.
    for rel in (
        Path("experiment/analyze.py"),
        Path("experiment/assess_symbolic_model.py"),
        Path("postprocessing/collate_blackbox_results.py"),
    ):
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(UPSTREAM_SRBENCH / rel, dst)

    method_name = install_methods(ROOT / "methods", tmp_path, "HROCH2", "10s")
    assert method_name == "HROCH2_10s"
    gen_method = tmp_path / "experiment" / "methods" / "HROCH2_10s.py"
    assert gen_method.is_file()
    method_src = gen_method.read_text(encoding="utf-8")
    assert "time_limit=10.0" in method_src or "10.0" in method_src

    patch_collate_blackbox(tmp_path, ["HROCH2_10s"])
    patch_analyze_noise_check(tmp_path)
    patch_analyze_local_runner(tmp_path)
    patch_assess_alarm_cleanup(tmp_path)

    analyze_txt = (tmp_path / "experiment" / "analyze.py").read_text(encoding="utf-8")
    assert "_target-noise" in analyze_txt
    assert "sys.executable" in analyze_txt

    assess_txt = (tmp_path / "experiment" / "assess_symbolic_model.py").read_text(encoding="utf-8")
    assert "signal.alarm(0)" in assess_txt

    collate_txt = (tmp_path / "postprocessing" / "collate_blackbox_results.py").read_text(encoding="utf-8")
    assert "'HROCH2_10s'" in collate_txt
