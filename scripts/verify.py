"""Check public evidence without loading models, arrays or external packages."""
from collections import defaultdict
from csv import DictReader
from hashlib import sha256
from itertools import product
import json
from math import isclose
from pathlib import Path
import re
from statistics import mean, median, stdev

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results"
RQ, EARLY, GROUPS, MAIN = [RESULTS / name for name in
                           ("01_rq2", "02_initial", "03_groups", "04_extended")]
MODELS = ("fcnn-mnist", "lenet5-mnist")
SEEDS, ROUNDS, RATIOS = ("42", "43"), ("1", "2", "3"), ("1", "3", "5")
METHODS = ("vanilla", "mure", "adaptive")
SAVINGS = (("mure", "vanilla"), ("adaptive", "vanilla"), ("adaptive", "mure"))
GRID = set(product(MODELS, RATIOS, SEEDS, ROUNDS))
TRIPLE = ("model", "pct", "seed", "repeat")


def require(test, hint):
    if not test:
        raise ValueError(str(hint))


def close(x, y, hint):
    require(isclose(float(x), float(y), rel_tol=1e-11, abs_tol=1e-10), (hint, x, y))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(DictReader(f))


def index(data, keys):
    result = {}
    for row in data:
        key = tuple(str(row[name]) for name in keys)
        require(key not in result, ("duplicate", key))
        result[key] = row
    return result


def saving(base, method):
    require(float(base) > 0 and float(method) > 0, "Nonpositive elapsed time")
    return 100 * (1 - float(method) / float(base))


def check_files():
    checks = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    names = set()
    for line in checks:
        expected, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        require(ROOT in path.parents and name not in names, name)
        require(sha256(path.read_bytes()).hexdigest() == expected, f"Checksum mismatch for {name}")
        names.add(name)
    require(names, "Missing checksum records")
    cfg = read(ROOT / "configs/04_extended/setup_manifest.json")
    for name, expected in cfg["sources"].items():
        require(name in names and sha256((ROOT / name).read_bytes()).hexdigest() == expected, name)
    require(len(cfg["sources"]) == 14, "Unexpected source count")
    print(f"Integrity: {len(names)} files, including 14 source files in the recorded manifest.")


def check_rq2():
    keys = ("model", "ratio", "seed", "repeat")
    pairs = index(rows(RQ / "per_run.csv"), keys)
    records = index(rows(RQ / "comparisons.jsonl"), keys)
    summaries = index(rows(RQ / "summary.csv"), keys[:2])
    require(set(pairs) == set(records) == set(product(
        MODELS, ("0.01", "0.03", "0.05"), SEEDS, ("0", "1", "2"))), "01 coverage")
    gains = defaultdict(list)
    checks = 0
    for key, row in pairs.items():
        record = records[key]
        for field in ("vanilla_seconds", "memo_seconds", "mutants", "compared_predictions"):
            close(row[field], record[field], (key, field))
        gain = saving(row["vanilla_seconds"], row["memo_seconds"])
        close(gain, row["gain_pct"], key)
        close(gain, record["gain_pct"], key)
        gains[key[:2]].append(gain)
        require(int(row["classification_mismatches"]) == record["classification_mismatches"] == 0
                and record["dm_error_abs"] == record["classic_error_abs"] == 0
                and record["probability_outputs_hash_equal"] is True, key)
        require(int(row["compared_predictions"]) == 10000 * int(row["mutants"]), key)
        checks += int(row["compared_predictions"])
    require(len(summaries) == 6 and checks == 71_280_000, "01 totals")
    for key, values in gains.items():
        require(len(values) == int(summaries[key]["paired_runs"]) == 6, key)
        close(mean(values), summaries[key]["mean_individual_paired_gain_pct"], key)
    print(f"01: 36 RQ2 pairs, 72 executions, {checks:,} recorded class comparisons.")


def check_outputs(folder, runs):
    """Match final log lines and content fingerprints with retained measurements."""
    complete = rows(folder / "completions.jsonl")
    fields = TRIPLE + ("method",) if folder != GROUPS else ("boundary", "repeat", "method")
    signatures = index(rows(folder / "fingerprints.csv"), fields)
    require(len(runs) == len(complete) and runs.keys() == signatures.keys(), folder.name)
    names = set()
    seen = {}
    for key, row in runs.items():
        record = signatures[key]
        require(record["mutants"] == row["mutants"], key)
        close(int(record["killed"]) / int(record["mutants"]), record["classic"], key)
        if folder == GROUPS:
            name = "boundary%s_%s_repeat%s.log" % (key[0], key[2], key[1])
        else:
            m, pct, seed, rep, method = key
            name = (f"{m}_seed{seed}_repeat{rep}_{method}.log" if folder == EARLY
                    else f"{m}_{seed}_{int(pct):02}_r{rep}_{method}.log")
        names.add(name)
        entries = [x["completion"] for x in complete if x["log"] == name]
        require(len(entries) == 1, name)
        event = entries[0]
        if folder == GROUPS:
            require((str(event["boundary"][0]), str(event["repeat"]), event["forced_route"]) == key, name)
            close(row["group_total_seconds"], event["group_total_seconds"], name)
            require(not record["probability_audit_sha256"], name)
        else:
            require((event["model"], str(event["seed"]), str(event["repeat"]), event["method"])
                    == (m, seed, rep, method), name)
            close(row["seconds"] if folder == EARLY else row["elapsed_s"], event["seconds"], name)
            dm_key = "deepmutation_score" if folder == EARLY else "dm_score"
            close(row["classic_score"], record["classic"], key)
            close(row[dm_key], record["deepmutation"], key)
            close(event["classic_score"], record["classic"], key)
            close(event["deepmutation_score"], record["deepmutation"], key)
            close(row[dm_key], int(row["killed_class_sum"]) / (10 * int(row["mutants"])), key)
            require(re.fullmatch("[0-9a-f]{64}", record["probability_audit_sha256"]), key)
        for field in ("labels_sha256", "killed_ids_sha256"):
            require(re.fullmatch("[0-9a-f]{64}", record[field]), (key, field))
        signature = tuple(record[k] for k in ("labels_sha256", "killed_ids_sha256",
                                             "probability_audit_sha256", "classic", "deepmutation"))
        require(seen.setdefault(key[:-1], signature) == signature, ("output disagreement", key))
    require(len(names) == len(complete), folder.name)


def check_early():
    full = index([dict(row, pct="1") for row in rows(EARLY / "per_run.csv")], TRIPLE + ("method",))
    require(set(full) == set(product(MODELS, ("1",), SEEDS, ROUNDS, METHODS)), "02 coverage")
    check_outputs(EARLY, full)
    pairs = index(rows(EARLY / "prediction_pairs.csv"), ("model", "seed", "repeat", "method"))
    require(set(pairs) == set(product(MODELS, SEEDS, ROUNDS, METHODS[1:])), "02 checks")
    count = 0
    for (m, s, r, method), row in pairs.items():
        v = full[m, "1", s, r, "vanilla"]
        other = full[m, "1", s, r, method]
        require(int(row["class_differences"]) == 0 and all(row[k] == "True" for k in
                ("killed_ids_equal", "scores_equal", "input_hashes_equal")), row)
        require(int(row["compared_predictions"]) == int(v["mutants"]) * 10000, row)
        count += int(row["compared_predictions"])
        close(saving(v["seconds"], other["seconds"]), row["gain_vs_vanilla_pct"], method)
    data = read(EARLY / "comparison.json")
    require(count == data["total_predicted_class_comparisons"] == 47_520_000, "02 total")
    summary = index(rows(EARLY / "summary.csv"), ("model", "method"))
    for model, method in product(MODELS, METHODS):
        times = [float(full[model, "1", seed, rep, method]["seconds"])
                 for seed, rep in product(SEEDS, ROUNDS)]
        for field, func in (("mean", mean), ("sd", stdev), ("min", min), ("max", max)):
            close(func(times), summary[model, method]["seconds_" + field], (model, method))
    print(f"02: 36 early 1% executions, {count:,} recorded class comparisons.")


def check_groups():
    full = index(rows(GROUPS / "group_times.csv"), ("boundary", "repeat", "forced_route"))
    require(set(full) == set(product(("0", "2"), ROUNDS, ("full", "cache"))), "03 coverage")
    check_outputs(GROUPS, full)
    pairs = index(rows(GROUPS / "group_pairs.csv"), ("boundary", "repeat"))
    summary = read(GROUPS / "group_summary.json")
    checks = 0
    for g in summary["groups"]:
        boundary = str(g["boundary"])
        times = defaultdict(list)
        for rep in ROUNDS:
            pair = pairs[boundary, rep]
            for route in ("full", "cache"):
                row = full[boundary, rep, route]
                require(row["automatic_route"] == pair["automatic_route"] == g["automatic_route"], pair)
                t = float(row["group_total_seconds"])
                close(t, pair[route + "_seconds"], pair)
                # Each field is printed to six decimal places. Match run_group.py.
                parts = float(row["cache_setup_seconds"]) + float(row["group_execution_seconds"])
                require(abs(t - parts) <= 0.000002, ("group timing components", pair))
                times[route].append(t)
            require(pair["scores_and_killed_ids_match"] == "True" and int(pair["class_mismatches"]) == 0, pair)
            require(int(pair["class_prediction_comparisons"]) == 10000 * g["mutants"], pair)
            checks += int(pair["class_prediction_comparisons"])
        for route in times:
            close(mean(times[route]), g[route + "_mean_s"], boundary)
        close(mean(times["full"]) - mean(times["cache"]), g["mean_full_minus_cache_s"], boundary)
    require(len(pairs) == 6 and checks == summary["prediction_comparisons"] == 3_480_000, "03 total")
    print(f"03: 12 forced-route executions, {checks:,} recorded class comparisons.")


def check_main():
    keys = TRIPLE + ("method",)
    run = index(rows(MAIN / "runs.csv"), keys)
    schedule = index(read(ROOT / "configs/04_extended/schedule.json"), keys)
    pairs = index(rows(MAIN / "paired_times.csv"), TRIPLE)
    tests = index(rows(MAIN / "prediction_checks.csv"), keys)
    summary = index(rows(MAIN / "summary.csv"), TRIPLE[:2])
    sensitivity = index(rows(MAIN / "sensitivity.csv"), TRIPLE[:2] + ("comparison",))
    routes = index(rows(MAIN / "routes.csv"), TRIPLE[:3])
    inputs = read(ROOT / "configs/04_extended/setup_manifest.json")
    archives = {(x["model"], str(round(x["ratio"] * 100)), str(x["seed"])): x for x in inputs["inputs"]}
    require(set(pairs) == GRID and len(summary) == 6 and len(sensitivity) == 18, "04 grid")
    require(len(run) == len(schedule) == 108 and len(tests) == 72, "04 records")
    require(len(routes) == len(archives) == 12, "04 archives")
    check_outputs(MAIN, run)
    groups = defaultdict(list)
    for row in rows(MAIN / "group_decisions.csv"):
        groups[tuple(row[k] for k in TRIPLE)].append(row)
    require(set(groups) == GRID, "04 group coverage")
    checks = arrays = 0
    for key, pair in pairs.items():
        ref = archives[key[:3]]
        route = routes[key[:3]]
        require(int(route["mutants"]) == ref["mutants"], key)
        for path in ("cache", "full"):
            count = sum(int(g["mutants"]) for g in groups[key] if g["route"] == path)
            require(count == int(route[path]), (key, path))
        order, times = {}, {}
        for method in METHODS:
            k = key + (method,)
            row = run[k]
            order[method] = int(row["order"])
            require(order[method] == schedule[k]["position"], k)
            require(row["model_sha256"] == ref["model_file"]["sha256"]
                    and row["archive_sha256"] == ref["archive"]["sha256"]
                    and row["dataset_sha256"] == inputs["dataset"]["sha256"], k)
            times[method] = float(row["elapsed_s"])
            close(times[method], pair[method + "_s"], k)
            if method != "vanilla":
                test = tests[k]
                require(test["same_inputs"] == "True" and test["reference"] == "vanilla", k)
                require(all(float(test[x]) == 0 for x in ("class_mismatches", "mutants_with_mismatch",
                        "probability_hash_mismatches", "killed_id_symmetric_diff", "classic_abs_diff",
                        "dm_abs_diff")), k)
                require(int(test["class_checks"]) == ref["mutants"] * 10000, k)
                checks += int(test["class_checks"])
                arrays += int(test["mutants"])
        require(sorted(order.values()) == [1, 2, 3], key)
        require(pair["order"] == " > ".join(sorted(order, key=order.get)), key)
        for method, base in SAVINGS:
            close(saving(times[base], times[method]), pair[f"{method}_vs_{base}_pct"], key)
    for key in sorted(archives):
        for method in METHODS:
            positions = [int(run[key + (rep, method)]["order"]) for rep in ROUNDS]
            require(sorted(positions) == [1, 2, 3], (key, method))
    totals = read(MAIN / "validation.json")
    require(checks == totals["class_checks"] == 142_560_000 and totals["class_mismatches"] == 0, "04 classes")
    require(arrays == totals["checked_probability_arrays"] == 14_256, "04 probability checks")
    require(sum(int(x["mutants"]) for x in routes.values()) == totals["mutants"] == 2376, "04 mutants")
    close(sum(float(x["elapsed_s"]) for x in run.values()), totals["seconds_measured"], "04 measured time")
    print(f"04: 108 executions, {checks:,} recorded class comparisons and {arrays:,} probability checks.")
    for key in product(MODELS, RATIOS):
        batch = [pairs[key + (s, r)] for s, r in product(SEEDS, ROUNDS)]
        s = summary[key]
        for path in ("cache", "full"):
            require(sum(int(routes[key + (seed,)][path]) for seed in SEEDS) == int(s[path]), key)
        for method in METHODS:
            close(mean(float(row[method + "_s"]) for row in batch), s[method + "_mean_s"], key)
        for method, base in SAVINGS:
            measure = f"{method}_vs_{base}"
            later = sensitivity[key + (measure,)]
            gains = [float(row[measure + "_pct"]) for row in batch]
            subset = [g for g, row in zip(gains, batch) if row["repeat"] != "1"]
            close(mean(gains), s[measure + "_pct"], key)
            close(median(gains), s[measure + "_median_pct"], key)
            close(mean(subset), later["rounds_2_3_mean_pct"], key)
            require(sum(g > 0 for g in gains) == int(s[measure + "_wins"]), key)
            if measure == "adaptive_vs_mure":
                print(f"    {key[0]:13} {key[1]}%   mean {mean(gains):+6.2f}%   "
                      f"median {median(gains):+6.2f}%   wins {sum(g > 0 for g in gains)}/6")


def verify():
    check_files()
    check_rq2()
    check_early()
    check_groups()
    check_main()
    print("PASS: published records agree. No raw prediction arrays or models were loaded.")


if __name__ == "__main__":
    verify()
