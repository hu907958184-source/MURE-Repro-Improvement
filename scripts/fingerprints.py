"""Rebuild per-run fingerprints from trusted local prediction outputs. Needs NumPy."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

BASE = Path(__file__).resolve().parents[1] / "docs" / "results"
NAMES = {"02": "02_initial", "03": "03_groups", "04": "04_extended"}


def fingerprint(obj):
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256(text.encode("ascii")).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def records(folder, batch):
    sources = sorted((folder / "results").rglob("*.json"))
    status = load(folder / "run_status.json")["done"] if batch == "04" else {}
    for path in sources:
        if path.stem.endswith("_audit"):
            continue
        row = load(path)
        method = path.stem
        if method not in (("cache", "full") if batch == "03" else ("vanilla", "mure", "adaptive")):
            continue
        label = path.with_name(method + "_labels.npz")
        ratio = round(row["ratio"] * 100)
        if batch == "04":
            key = f"{row['model']}_{row['seed']}_{ratio:02}_r{row['repeat']}_{method}"
            file_hash = status[key]["files"][label.name]
            if not label.exists():
                label = folder / "predictions" / (file_hash + ".npz")
            if sha256(label.read_bytes()).hexdigest() != file_hash:
                raise ValueError("Changed NPZ for " + key)
        with np.load(label, allow_pickle=False) as archive:
            ids = sorted(archive.files)
            if len(ids) != row["mutants"] or len(set(ids)) != len(ids):
                raise ValueError("Unexpected mutant count")
            labels = {}
            for uid in ids:
                values = archive[uid]
                if values.dtype != np.uint8 or values.shape != (10000,) or values.max() > 9:
                    raise ValueError("Invalid class vector")
                labels[uid] = sha256(values.tobytes(order="C")).hexdigest()
        killed = sorted(str(uid) for uid in row["killed_mutant_ids"])
        if not set(killed).issubset(labels) or len(set(killed)) != len(killed):
            raise ValueError("Invalid killed ID set")
        probabilities = ""
        if batch != "03":
            audit = load(path.with_name(method + "_audit.json"))
            if set(audit) != set(ids):
                raise ValueError("Audit IDs differ from label IDs")
            probabilities = fingerprint(audit)
        yield dict(model=row["model"], pct=ratio, seed=row["seed"], repeat=row["repeat"],
                   boundary=row["boundary"][0] if batch == "03" else "", method=method,
                   mutants=len(ids), killed=len(killed), classic=row["classic_score"],
                   deepmutation=row["deepmutation_score"], labels_sha256=fingerprint(labels),
                   killed_ids_sha256=fingerprint(killed), probability_audit_sha256=probabilities)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", choices=NAMES)
    parser.add_argument("directory", type=Path, help="unpacked batch containing results/")
    parser.add_argument("--export", type=Path, help="write a new CSV instead of checking the published CSV")
    args = parser.parse_args()
    data = list(records(args.directory, args.batch))
    expected = {"02": 36, "03": 12, "04": 108}[args.batch]
    if len(data) != expected:
        sys.exit(f"Expected {expected} runs, got {len(data)}")
    if args.export:
        with args.export.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
        return
    with (BASE / NAMES[args.batch] / "fingerprints.csv").open(encoding="utf-8-sig", newline="") as f:
        saved = list(csv.DictReader(f))
    actual = [{key: str(value) for key, value in record.items()} for record in data]
    if actual != saved:
        sys.exit("These outputs differ from the archived experiment.")
    print(f"{args.batch} · all {expected} run fingerprints agree with the archive.")


if __name__ == "__main__":
    main()
