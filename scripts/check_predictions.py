"""Recount class differences by mutant ID from the released NPZ files, without inference."""
import argparse
import csv
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np

from fingerprints import fingerprint, NAMES

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "docs" / "results"
EXPECTED = {"01": (72, 36, 71280000), "02": (36, 24, 47520000),
            "03": (12, 6, 3480000), "04": (108, 72, 142560000)}


def check(value, message):
    if not value:
        raise ValueError(str(message))


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def as_key(row):
    return (row["model"], int(row["seed"]), int(row["pct"]),
            int(row["repeat"]), str(row["boundary"]))


def hashed_file(folder, digest, suffix):
    check(re.fullmatch("[0-9a-f]{64}", digest), "Invalid hash")
    path = folder / (digest + suffix)
    check(sha256(path.read_bytes()).hexdigest() == digest, f"File hash mismatch for {path.name}")
    return path


@lru_cache(maxsize=30)
def labels(root, digest):
    path = hashed_file(root / "npz", digest, ".npz")
    with np.load(path, allow_pickle=False) as saved:
        ids = sorted(saved.files)
        check(len(ids) == len(set(ids)) and all(s.isdigit() for s in ids), "Bad NPZ keys")
        arrays = [saved[k] for k in ids]
        check(all(v.dtype == np.uint8 and v.shape == (10000,) and v.max() < 10 for v in arrays),
              "Expected 10,000 uint8 class predictions per mutant")
        summary = fingerprint({k: sha256(v.tobytes()).hexdigest() for k, v in zip(ids, arrays)})
        return tuple(ids), np.stack(arrays), summary


@lru_cache(maxsize=30)
def audit(root, digest):
    path = hashed_file(root / "probability-audits", digest, ".json")
    data = json.loads(path.read_bytes())
    check(all(x["shape"] == [10000, 10] and x["dtype"] == "float32"
              and re.fullmatch("[0-9a-f]{64}", x["sha256"]) for x in data.values()),
          "Unexpected probability audit")
    return data, fingerprint(data)


def verify_run(root, row, public, rq2, raw04):
    batch = row["batch"]
    method = row["method"]
    m, s, q, r, b = as_key(row)
    key = (m, s, q, r, b, method)
    check(re.fullmatch(r"records/0[1-4]/[a-z0-9_-]+\.json", row["record"]), "Unsafe record path")
    d = json.loads((root / row["record"]).read_bytes())
    check((d["model"], d["seed"], round(d["ratio"] * 100), d["repeat"]) == key[:4], key)
    check(d.get("method", d.get("forced_route")) == method, key)
    check(str(d.get("boundary", [""])[0]) == b, key)
    ids, vectors, summary = labels(root, row["labels_sha256"])
    check(len(ids) == int(row["mutants"]) == d["mutants"], key)
    digest = row["probability_file_sha256"]
    if batch == "03":
        check(not digest, key)
        probabilities, prob_hash = None, ""
    else:
        probabilities, prob_hash = audit(root, digest)
        check(set(probabilities) == set(ids), key)
    classic = d["classic_score"]
    dm = d["dm_score"] if batch == "01" else d["deepmutation_score"]
    killed = None
    if batch == "01":
        archived = rq2[key[:4]]
        check(archived[method + "_seconds"] == d["seconds"], key)
        check(archived[method + "_dm"] == dm and archived[method + "_classic"] == classic, key)
    else:
        item = public[key]
        killed = sorted(str(uid) for uid in d["killed_mutant_ids"])
        check(len(killed) == len(set(killed)) and set(killed).issubset(ids), key)
        check(fingerprint(killed) == item["killed_ids_sha256"], key)
        check(summary == item["labels_sha256"] and prob_hash == item["probability_audit_sha256"], key)
        check(float(item["classic"]) == classic == len(killed) / len(ids), key)
        check(float(item["deepmutation"]) == dm == d["killed_class_sum"] / (10 * len(ids)), key)
        if batch == "04":
            check(row["labels_sha256"] == raw04[key[:4] + (method,)], key)
    return ids, vectors, probabilities, (classic, dm, killed)


def verify_batch(root, batch, records):
    public, rq2, raw04 = {}, {}, {}
    if batch == "01":
        for line in (PUBLIC / "01_rq2/comparisons.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            rq2[row["model"], row["seed"], round(row["ratio"] * 100), row["repeat"]] = row
    else:
        source = PUBLIC / NAMES[batch]
        public = {as_key(x) + (x["method"],): x for x in table(source / "fingerprints.csv")}
        if batch == "04":
            raw04 = {(x["model"], int(x["seed"]), int(x["pct"]), int(x["repeat"]), x["method"]):
                     x["labels_npz_sha256"] for x in table(source / "runs.csv")}
    groups = defaultdict(dict)
    for row in records:
        if row["batch"] != batch:
            continue
        slot = groups[as_key(row)]
        check(row["method"] not in slot, "Duplicate run")
        slot[row["method"]] = verify_run(root, row, public, rq2, raw04)
    methods = {"01": ["vanilla", "memo"], "03": ["full", "cache"]}.get(
        batch, ["vanilla", "mure", "adaptive"])
    comparisons = differences = pairs = probability_count = 0
    for key, group in groups.items():
        check(sorted(group) == sorted(methods), key)
        ids, ref, hashes, scores = group[methods[0]]
        for method in methods[1:]:
            others, actual, other_hashes, other_scores = group[method]
            check(ids == others, ("mutant ID mismatch", key))
            pairs += 1
            comparisons += ref.size
            differences += int(np.count_nonzero(ref != actual))
            check(scores == other_scores, ("scores or killed IDs differ", key))
            if hashes is not None:
                check(hashes == other_hashes, ("probability audit mismatch", key))
                probability_count += len(ids)
    executions = sum(len(x) for x in groups.values())
    check((executions, pairs, comparisons) == EXPECTED[batch], (batch, "coverage"))
    print(f"{batch}: {executions} executions, {pairs} pairs, {comparisons:,} class comparisons, "
          f"{differences:,} differences, {probability_count:,} probability-hash comparisons")
    check(differences == 0, "Class labels differ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=ROOT / "evidence")
    parser.add_argument("--batch", choices=EXPECTED, help="check one batch only")
    args = parser.parse_args()
    records = table(args.evidence / "runs.csv")
    check(len(records) == 228 and len({r["labels_sha256"] for r in records}) == 25, "Index coverage")
    for batch in ([args.batch] if args.batch else EXPECTED):
        verify_batch(args.evidence, batch, records)
    print("PASS: archived predictions agree within every selected pair.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError) as exc:
        sys.exit(f"Prediction check failed: {exc}")
