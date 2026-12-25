"""Offline result checks and preparation of isolated workspaces for MURE on MNIST."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib import metadata
import json
from pathlib import Path
import platform
import shutil
import sys

from scripts.verify import verify

ROOT = Path(__file__).resolve().parent
BATCH = {"01": "01_rq2", "02": "02_initial", "03": "03_groups", "04": "04_extended"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def config(batch):
    return ROOT / "configs" / BATCH[batch] / "setup_manifest.json"


def check_env():
    print("Python", platform.python_version(), "(recorded 3.9.13)")
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        name, expected = line.split("==")
        try:
            found = metadata.version(name)
        except metadata.PackageNotFoundError:
            found = "missing"
        status = "OK" if found == expected else "differs"
        print(f"{name:18} {found:12} recorded {expected:10} {status}")


def plan(args):
    """Collect a copy plan after checking inputs. Never load weights or pickle data here."""
    batch, src, target = args.batch, args.inputs.resolve(), args.output.resolve()
    require(not target.exists(), "Choose a new output directory. Existing paths are never reused.")
    require(not args.new_inputs or batch in ("02", "04"),
            "--new-inputs only applies to 02 and 04 with fresh outputs of 01.")
    require(not args.saved or batch == "01", "--saved is for batch 01 only")
    input_folder = "results" if args.saved else "inputs"
    base = "02" if batch in ("02", "03") else "04"
    cfg = read(config(base))
    payload = {}
    work = Path("rq1_three_methods") if batch == "03" else Path(".")
    code = Path("diagnostic") if batch == "03" else Path(".")

    def add(path, rel, expected=None):
        if not path.is_file():
            raise ValueError(f"Missing required input {path}")
        checksum = digest(path)
        if expected and checksum != expected:
            raise ValueError(f"SHA-256 mismatch for {path.name} at {rel}")
        payload[Path(rel)] = (path, checksum)
        return {"sha256": checksum, "bytes": path.stat().st_size}

    for script in sorted((ROOT / "scripts" / BATCH[batch]).glob("*.py")):
        add(script, code / script.name)
    add(ROOT / "sources/CC0-1.0.txt", "UPSTREAM_CC0.txt")
    add(ROOT / "requirements.txt", "requirements.txt")
    add(src / "data/mnist.npz", work / "data/mnist.npz", cfg["dataset"]["sha256"])
    for rel, checksum in read(config("04"))["sources"].items():
        if batch == "01":
            original = Path(rel).relative_to("sources")
            if original.parts[0] == "original":
                add(ROOT / rel, Path("official/src") / original.relative_to("original"), checksum)
        else:
            add(ROOT / rel, work / rel, checksum)
    if batch == "01" and not args.saved:
        return payload, None
    if batch == "04":
        add(config("04").with_name("schedule.json"), "schedule.json")
    if not args.new_inputs:
        add(config(base), work / "setup_manifest.json")
    for item in cfg["inputs"]:
        model, seed = item["model"], item["seed"]
        if batch == "03" and (model, seed) != ("fcnn-mnist", 42):
            continue
        prefix = Path(model) / f"seed_{seed}"
        ratio_dir = prefix / "generation_00" / f"ratio_{round(item['ratio'] * 100):02}"
        saved = src / "results"
        record = saved / ratio_dir / "generation.json"
        add(record, work / input_folder / ratio_dir / "generation.json")
        generation = read(record)
        if args.new_inputs:
            train = read(saved / prefix / "training.json")
            require((train["model"], train["seed"], train["dataset_sha256"], train["epochs"])
                    == (model, seed, cfg["dataset"]["sha256"], 100), "Unexpected training record")
            require(generation["model_sha256"] == train["model_sha256"]
                    and generation["dataset_sha256"] == train["dataset_sha256"],
                    "Training and generation records disagree")
            item["model_file"]["sha256"] = train["model_sha256"]
            item["archive"]["sha256"] = generation["archive_sha256"]
        require((generation["model"], generation["seed"], generation["generation"],
                 generation["ratio"], generation["mutants"], generation["archive_sha256"])
                == (model, seed, 0, item["ratio"], item["mutants"], item["archive"]["sha256"]),
                f"Inconsistent generation record {ratio_dir}")
        for field, rel in (("model_file", prefix / "model.keras"),
                           ("archive", ratio_dir / "mutants.tar.gz")):
            item[field] = add(saved / rel, work / input_folder / rel, item[field]["sha256"])
    if args.new_inputs:
        cfg.pop("created_utc", None)
        cfg["note"] = "New local training and generation. Independent of archived measurements."
        return payload, cfg
    return payload, None


def prepare(args):
    payload, fresh = plan(args)
    dest = args.output.resolve()
    if args.check_only:
        print(f"Preflight passed for {len(payload)} files. No output written.")
        return
    dest.mkdir(parents=True, exist_ok=False)
    for rel, (source, expected) in sorted(payload.items()):
        path = dest / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, path)
        require(digest(path) == expected, f"Copied bytes differ for {rel}")
    if fresh:
        (dest / "setup_manifest.json").write_text(json.dumps(fresh, indent=2), encoding="utf-8")
    print(f"Prepared batch {args.batch} in {dest}. No experiments have run.")


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("check", help="verify the public results using the standard library")
    commands.add_parser("env", help="compare package metadata with recorded versions")
    stage = commands.add_parser("prepare", help="copy trusted inputs to an empty workspace")
    stage.add_argument("batch", choices=BATCH)
    stage.add_argument("--inputs", type=Path, required=True, help="root with data/ and, for 02-04, results/")
    stage.add_argument("--output", type=Path, required=True, help="a directory that does not yet exist")
    stage.add_argument("--check-only", action="store_true", help="verify inputs without copying")
    stage.add_argument("--saved", action="store_true",
                       help="01 only, prepare the recorded models and mutants for testing without training")
    stage.add_argument("--new-inputs", action="store_true",
                       help="02/04 only, use trusted new training records produced by 01")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O. The archived analyzers require assertions.")
    try:
        if args.action == "check":
            verify()
        elif args.action == "env":
            check_env()
        else:
            prepare(args)
    except (OSError, ValueError, KeyError, AssertionError) as error:
        sys.exit(f"Check failed: {error}")


if __name__ == "__main__":
    main()
