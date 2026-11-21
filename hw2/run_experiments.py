"""Launch named HW2 experiments as isolated processes, with separate logs."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4


EXPERIMENTS = (
    "01_01_simple_cem", "01_02_cem_eval", "01_03_horizon5", "01_04_horizon10", "01_05_horizon15",
    "01_06_samples50", "01_07_samples100", "01_08_samples200", "02_01_policy_training",
    "02_02_policy_lr_ablation", "02_03_policy_only", "02_04_policy_cem", "02_05_policy_cem100",
    "02_06_policy_cem_lr_ablation",
    "03_dreamer_cem", "04_01_dreamer_policy", "04_02_dreamer_policy_cem",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments", nargs="+", choices=EXPERIMENTS)
    parser.add_argument("--parallel", type=int, default=1,
                        help="Maximum simultaneous runs; default 1 for a single GPU.")
    parser.add_argument("--override", action="append", default=[],
                        help="Hydra override applied to every run; repeat as needed.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.parallel < 1:
        parser.error("--parallel must be >= 1")
    script = Path(__file__).resolve().with_name("dreamer_model_trainer.py")
    log_dir = Path.cwd() / "data" / "hw2" / "launch_logs"
    if not args.dry_run:
        log_dir.mkdir(parents=True, exist_ok=True)

    def run(name):
        command = [sys.executable, str(script), f"+experiment={name}", *args.override]
        print(f"{name}: {command}", flush=True)
        if args.dry_run:
            return name, 0, None
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
        log_path = log_dir / f"{name}_{stamp}_{uuid4().hex[:8]}.log"
        env = dict(os.environ, PYTHONNOUSERSITE="1", HYDRA_FULL_ERROR="1")
        print(f"{name}: log {log_path}", flush=True)
        with log_path.open("w") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        return name, result.returncode, log_path

    failed = False
    with ThreadPoolExecutor(max_workers=args.parallel) as executor:
        futures = [executor.submit(run, name) for name in args.experiments]
        for future in as_completed(futures):
            name, code, log = future.result()
            print(f"{name}: exit={code}, log={log}", flush=True)
            failed |= code != 0
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
