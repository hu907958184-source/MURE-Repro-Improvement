"""Run one fresh MNIST RQ2 grid in a prepared workspace. Preview by default."""
import argparse
from itertools import product
import json
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

from compare_results import collect_rows, compare_pair

ROOT = Path(__file__).resolve().parent


def verify_saved():
    path = ROOT / "setup_manifest.json"
    if not path.is_file():
        raise ValueError("Use run.py prepare 01 --saved first.")
    cfg = json.loads(path.read_text(encoding="utf-8"))
    required = {ROOT / "data/mnist.npz": cfg["dataset"]["sha256"]}
    for item in cfg["inputs"]:
        prefix = ROOT / "results" / item["model"] / f"seed_{item['seed']}"
        required[prefix / "model.keras"] = item["model_file"]["sha256"]
        archive = ROOT / "results" / Path(item["archive_path"]).relative_to("inputs")
        required[archive] = item["archive"]["sha256"]
    if len(required) != 17:
        raise ValueError("Expected 4 models, 12 mutant archives and MNIST.")
    for file, expected in required.items():
        if sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Input digest mismatch at {file}")
    if any(f.is_file() and f.name not in ("generation.json", "model.keras", "mutants.tar.gz")
           for f in (ROOT / "results").rglob("*")):
        raise ValueError("Use a fresh workspace without earlier test outputs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="execute the selected grid")
    parser.add_argument("--saved", action="store_true", help="use verified saved models and mutants")
    args = parser.parse_args()
    counts = dict(train=0, generate=0, test=0)
    if args.saved:
        verify_saved()
    if args.execute and not args.saved and (ROOT / "results").exists():
        parser.error("Use a freshly prepared workspace with no results/ directory.")
    if args.execute and not (ROOT / "data/mnist.npz").is_file():
        parser.error("Use run.py prepare 01 first.")
    for model, seed in product(("fcnn-mnist", "lenet5-mnist"), (42, 43)):
        def call(task, *options):
            counts[task] += 1
            command = [sys.executable, "run_experiment.py", task, "--model", model,
                       "--seed", str(seed), *options]
            if args.execute:
                print(" ".join(command[1:]), flush=True)
                subprocess.run(command, cwd=ROOT, check=True)

        if not args.saved:
            call("train")
        for pct in (1, 3, 5):
            ratio = str(pct / 100)
            folder = ROOT / "results" / model / f"seed_{seed}" / "generation_00" / f"ratio_{pct:02}"
            if not args.saved:
                call("generate", "--ratio", ratio)
            for rep in range(3):
                for method in ("vanilla", "memo"):
                    call("test", "--ratio", ratio, "--method", method, "--repeat", str(rep))
                if args.execute and compare_pair(folder, rep) is None:
                    raise RuntimeError("Missing test outputs")
    print("Executed" if args.execute else "Preview only", counts)
    if args.execute:
        rows = collect_rows(ROOT)
        if len(rows) != 36:
            raise RuntimeError("Incomplete grid")
        print("Paired comparisons written to local_results.csv")


if __name__ == "__main__":
    main()
