"""Execute all code cells of a Jupyter notebook headlessly with Agg backend (no jupyter required)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time


def run_notebook(nb_path: Path, cwd: Path | None = None) -> None:
    os.environ["MPLBACKEND"] = "Agg"
    nb_path = nb_path.resolve()
    work_dir = cwd.resolve() if cwd is not None else nb_path.parent
    orig_cwd = Path.cwd()

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    ns: dict[str, object] = {}

    import matplotlib.pyplot as plt

    try:
        os.chdir(work_dir)
        if str(work_dir) not in sys.path:
            sys.path.insert(0, str(work_dir))

        t0 = time.perf_counter()
        executed = 0
        for idx, cell in enumerate(nb.get("cells", [])):
            if cell.get("cell_type") != "code":
                continue
            code = "".join(cell.get("source", []))
            if not code.strip():
                continue
            exec(compile(code, f"{nb_path.name}:cell{idx}", "exec"), ns)
            plt.close("all")
            executed += 1

        dt = time.perf_counter() - t0
        print(f"Executed {nb_path.name} ({executed} code cells) in {dt:.1f}s")
    finally:
        os.chdir(orig_cwd)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--cwd", type=Path, default=None)
    args = parser.parse_args()
    run_notebook(args.notebook, args.cwd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
