"""Replay the recorded experiments or regenerate the Monte Carlo records."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from shutil import copyfile

BASE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--simulate",
        choices=("ab", "c", "all"),
        help="regenerate A/B, C, or both; E always uses the archived summary",
    )
    parser.add_argument("--threads", type=int, help="Numba worker count for experiment C")
    args = parser.parse_args()
    if args.threads is not None and (args.threads < 1 or args.simulate not in ("c", "all")):
        parser.error("--threads requires a positive value and --simulate c or all")
    if not __debug__:
        parser.error("Run without -O or PYTHONOPTIMIZE: the numerical checks use assertions.")
    folder = BASE / "output" / ("simulate-" + args.simulate if args.simulate else "replay")
    folder.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, TRBPS_OUTPUT=str(folder), MPLBACKEND="Agg")

    def run(script, *flags):
        print(f"\nRunning {script}", flush=True)
        subprocess.run(
            [sys.executable, BASE / "scripts" / script, *flags], cwd=BASE, env=env, check=True
        )

    def load(*names):
        for name in names:
            copyfile(BASE / "records" / name, folder / name)

    if args.simulate in ("ab", "all"):
        run("trials.py")
    else:
        load("trials.csv", "design.csv", "window_pilot.csv")
    run("intervals.py")
    run("costs.py")
    if args.simulate in ("c", "all"):
        run("terminal.py", *(["--threads", str(args.threads)] if args.threads else []))
    else:
        load("paths.csv")
    run("summarize.py")
    run("ball.py")
    load("logistic.json")
    run("draw.py")
    if args.simulate is None:
        run("check.py")
    print(f"\nResults: {folder}\nE: figure from archived summary only.")


if __name__ == "__main__":
    main()
