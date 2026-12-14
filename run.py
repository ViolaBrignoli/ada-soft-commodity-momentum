"""
run.py
======

AI use: written with Claude (Anthropic) as a coding assistant;

The one command that runs the whole project, stage by stage, and measures how long each step takes.

    python run.py                      # everything (download, prepare, forecast, evaluate, studies, robustness, tables)
    python run.py --skip-download      # reuse data/raw
    python run.py --fast               # quick check: no Gaussian process, no LSTM, fewer bootstrap draws and simulations
    python run.py --stage prepare forecast       # only some stages (see `python run.py --list`)

The output of every step is shown on the screen and also saved in logs/ (a scratch folder that is not part of the
repository); the time of every step is written to results/run_time.csv, which is what the README reports as the running
time. A step that fails stops the run and says which stage to repeat; every stage is safe to repeat.
"""

import argparse
import csv
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = Path(os.environ.get("ADA_WORKDIR", ROOT))    # where data/, results/ and logs/ are written (the repository by default)
SRC = ROOT / "src"
PY = sys.executable

# (stage, step label, module, extra arguments, environment). {fast} arguments are added only with --fast.
FAST_MODELS = ["--models", "ridge", "lasso", "logit", "hgb"]


def steps(fast: bool, download: bool, robustness: bool, simulations: bool) -> list[tuple]:
    quick = ["--quick"] if fast else []
    out = []
    if download:
        out.append(("data", "download raw data (internet)", "ada.data.data_pull", [], {}))
    out += [
        ("prepare", "clean and align (weekly)", "ada.data.cleaning", [], {}),
        ("prepare", "features (weekly)", "ada.prep.features", [], {}),
        ("prepare", "features (daily)", "ada.prep.daily", [], {}),
        ("forecast", "walk-forward, main regime", "ada.forecast.walkforward", quick, {}),
        ("forecast", "walk-forward, stacked regime (fast models)", "ada.forecast.walkforward", ["--regime", "stacked"] + FAST_MODELS, {}),
        ("evaluate", "effective sample size", "ada.studies.stacking", ["--effective-only"], {}),
        ("evaluate", "backtest, tests, tables, figures", "ada.report.report", [], {}),
        ("studies", "interaction check", "ada.studies.interaction_check", [], {}),
        ("studies", "structured model and importance", "ada.studies.structured", [], {}),
        ("studies", "stacked against main", "ada.studies.stacking", [], {}),
        ("studies", "regional weather attribution", "ada.studies.regions", quick, {}),
        ("studies", "daily analysis, one-week label", "ada.studies.daily", quick, {}),
        ("studies", "is weather already in the price?", "ada.studies.priced_in", quick, {}),
    ]
    if simulations:
        out += [("simulations", "power analysis (fake data)", "ada.studies.power", quick, {}),
                ("simulations", "sample-size simulation (fake data)", "ada.studies.sample_size", quick, {})]
    if robustness:
        nasa = {"ADA_WEATHER_SOURCE": "nasa"}
        out += [("robustness", "NASA weather: clean and align", "ada.data.cleaning", [], nasa),
                ("robustness", "NASA weather: features", "ada.prep.features", [], nasa),
                ("robustness", "NASA weather: walk-forward (fast models)", "ada.forecast.walkforward", ["--quick"], nasa),
                ("robustness", "NASA weather: backtest, tests, tables", "ada.report.report", [], nasa),
                ("robustness", "NASA weather: regional attribution", "ada.studies.regions", quick, nasa),
                ("robustness", "ERA5 against NASA", "ada.studies.regions", ["--compare"], {})]
        soft = {"ADA_UNIVERSE": "softs3"}      # the three softs of the approved proposal on their own (results/robustness/softs3/)
        out += [("robustness", "three softs only: clean and align", "ada.data.cleaning", [], soft),
                ("robustness", "three softs only: features", "ada.prep.features", [], soft),
                ("robustness", "three softs only: walk-forward (fast models)", "ada.forecast.walkforward", ["--quick"], soft),
                ("robustness", "three softs only: backtest, tests, tables", "ada.report.report", [], soft),
                ("robustness", "three softs only: interaction check", "ada.studies.interaction_check", [], soft)]
        long = {"ADA_HORIZON": "13"}           # the same trade judged over 13 weeks instead of 4 (results/robustness/h13/)
        out += [("robustness", "13-week label: clean and align", "ada.data.cleaning", [], long),
                ("robustness", "13-week label: features", "ada.prep.features", [], long),
                ("robustness", "13-week label: walk-forward (fast models)", "ada.forecast.walkforward", ["--quick"], long),
                ("robustness", "13-week label: backtest, tests, tables", "ada.report.report", [], long)]
    out += [("tables", "LaTeX tables of the paper", "ada.report.paper_tables", [], {})]
    return out


def _tag(env: dict) -> str:
    """Log-file suffix that tells the weather-source, three-soft and 13-week variants apart."""
    return ("_nasa" if env.get("ADA_WEATHER_SOURCE") == "nasa" else "_softs3" if env.get("ADA_UNIVERSE") == "softs3"
            else "_h13" if env.get("ADA_HORIZON") == "13" else "")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the whole project.")
    parser.add_argument("--skip-download", action="store_true", help="reuse data/raw")
    parser.add_argument("--fast", action="store_true", help="quick check, not the final numbers")
    parser.add_argument("--skip-robustness", action="store_true", help="skip the NASA weather, three-soft and 13-week-label checks")
    parser.add_argument("--skip-simulations", action="store_true", help="skip the power and sample-size simulations")
    parser.add_argument("--stage", nargs="+", help="run only these stages")
    parser.add_argument("--list", action="store_true", help="list the steps and stop")
    args = parser.parse_args()

    plan = steps(args.fast, not args.skip_download, not args.skip_robustness, not args.skip_simulations)
    if args.stage:
        unknown = set(args.stage) - {p[0] for p in plan}
        if unknown:
            parser.error(f"unknown stage(s) {sorted(unknown)}; stages: {sorted({p[0] for p in plan}, key=[p[0] for p in plan].index)}")
        plan = [p for p in plan if p[0] in args.stage]
    if args.list:
        for i, (stage, label, module, extra, env) in enumerate(plan, 1):
            print(f"{i:2d}. [{stage}] {label}: python -m {module} {' '.join(extra)} {env or ''}")
        return 0

    (WORK / "logs").mkdir(exist_ok=True)
    (WORK / "results").mkdir(exist_ok=True)
    timing_path = WORK / "results" / "run_time.csv"
    fresh = not timing_path.exists() or not args.stage     # a partial run appends to the timing of the full run
    with timing_path.open("w" if fresh else "a", newline="") as fh:
        writer = csv.writer(fh)
        if fresh:
            writer.writerow(["step", "stage", "label", "seconds", "status", "fast", "python", "machine", "cpu_cores"])
        started_all = time.time()
        base_env = {**os.environ, "PYTHONPATH": str(SRC) + os.pathsep + os.environ.get("PYTHONPATH", ""),
                    "ADA_FAST": "1" if args.fast else "0", "PYTHONUNBUFFERED": "1"}
        for i, (stage, label, module, extra, env) in enumerate(plan, 1):
            log = WORK / "logs" / f"{i:02d}_{stage}_{module.rsplit('.', 1)[-1]}{_tag(env)}.log"
            print(f"\n== {i}/{len(plan)} [{stage}] {label} ==", flush=True)
            t0 = time.time()
            with log.open("w") as lf:
                proc = subprocess.Popen([PY, "-m", module, *extra], cwd=ROOT, env={**base_env, **env},
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                for line in proc.stdout:
                    print(line, end="")
                    lf.write(line)
                code = proc.wait()
            seconds = time.time() - t0
            writer.writerow([i, stage, label, round(seconds, 1), "ok" if code == 0 else f"FAILED ({code})",
                             int(args.fast), platform.python_version(), platform.platform(), os.cpu_count()])
            fh.flush()
            print(f"   -> {seconds:,.0f} s", flush=True)
            if code != 0:
                print(f"\nStep {i} failed (log: {log}). Fix the problem and run again; "
                      f"to repeat only this stage: python run.py --stage {stage}", file=sys.stderr)
                return code
        total = time.time() - started_all
        writer.writerow(["total", "", "all steps of this run", round(total, 1), "ok", int(args.fast),
                         platform.python_version(), platform.platform(), os.cpu_count()])
    print(f"\nDONE in {total / 60:.1f} minutes. Tables and figures are in results/, the time of each step in results/run_time.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
