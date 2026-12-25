# Reproducing MURE and testing adaptive caching on MNIST

**Does MURE save less time as more neurons are mutated? Can a group-level cache decision save additional time without changing predictions?**

We reproduce the MNIST part of RQ2 in [Ghanbari et al., *Provably Lossless Acceleration of DNN Mutation Testing via Memoization* (ISSTA 2026)](https://doi.org/10.1145/3832252). We then compare Vanilla, Original MURE and Adaptive MURE on FCNN and LeNet-5. The [authors’ implementation](https://github.com/ali-ghanbari/mure/tree/d11affaa708aef867d8b7a8dfc99999d807909e9) and [replication package](https://doi.org/10.5281/zenodo.21447443) are upstream resources. All timings below come from our own experiments.

[Release assets](https://github.com/hu907958184-source/MURE-Repro-Improvement/releases/tag/experiment-evidence-v1) · [Download guide](docs/artifacts.md) · [Results](#results-at-a-glance) · [Setup](#1-set-up-the-environment) · [Smoke test](#2-data-and-smoke-test) · [Experiments](#3-run-the-experiments) · [Outputs](#4-expected-outputs-and-runtime) · [Sources](docs/sources.md) · [Batch index](#experiment-index)

**Quick check** · From the repository root, run `python run.py check` with Python 3.9 or newer. This uses only the standard library and requires no training data. For an explanation of the checks, see [the evidence guide](docs/evidence.md).

**Release access** · Use the [current main branch](https://github.com/hu907958184-source/MURE-Repro-Improvement/tree/main) for the commands below. [Experiment evidence v1](https://github.com/hu907958184-source/MURE-Repro-Improvement/releases/tag/experiment-evidence-v1) targets the earlier results snapshot `71590bc`. Its automatic source ZIP predates the new verification scripts. All nine release files are public. The six input ZIPs contain the models and mutant archives. The remaining files are the prediction ZIP, the file inventory and the checksum list.

**Check the original class arrays** · Install NumPy and follow the [prediction guide](docs/artifacts.md) to compare all 228 executions by mutant ID. This download is 20.48 MB. No model training, inference or dataset download is needed.

```bash
python scripts/artifacts.py predictions --download
python scripts/check_predictions.py
```

## Results at a glance

**Reproduction (01).** As the nominal selection ratio increased from 1% to 3% to 5%, Original MURE’s mean time saving over Vanilla fell from **5.35% to 1.37% to −0.04%** on FCNN and from **60.50% to 51.10% to 41.71%** on LeNet-5. This is a partial reproduction of the trend. The [36 matched pairs](docs/results/01_rq2/per_run.csv) come from a smaller study than the authors’ experiment.

**Main comparison (04).** Each row below uses six new matched triples. The three runtime columns are mean seconds. Each savings column shows the **mean / median** of the six paired percentages for Adaptive MURE. Wins count the times Adaptive MURE finished before Original MURE.

| Model | Ratio | Vanilla (s) | Original (s) | Adaptive (s) | vs. Vanilla (%) | vs. Original (%) | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| FCNN | 1% | 63.67 | 61.56 | 56.50 | 11.13 / 5.08 | 7.94 / 1.42 | 6/6 |
| FCNN | 3% | 59.08 | 59.06 | 58.20 | 1.59 / 1.95 | 1.50 / 2.14 | 5/6 |
| FCNN | 5% | 59.83 | 58.09 | 60.63 | −1.60 / −1.43 | −6.71 / 0.67 | 3/6 |
| LeNet-5 | 1% | 226.84 | 98.75 | 98.41 | 56.74 / 56.15 | 0.14 / −0.05 | 3/6 |
| LeNet-5 | 3% | 226.42 | 127.64 | 130.39 | 41.64 / 44.85 | −2.50 / 0.42 | 5/6 |
| LeNet-5 | 5% | 228.45 | 154.03 | 145.51 | 36.53 / 36.26 | 5.50 / 0.80 | 4/6 |

[108 recorded timings](docs/results/04_extended/runs.csv) · [36 matched triples](docs/results/04_extended/paired_times.csv) · [Six summaries](docs/results/04_extended/summary.csv) · [Cache decisions](docs/results/04_extended/group_decisions.csv)

![Adaptive MURE versus Original MURE. Each row shows the six paired savings, mean, median and wins.](docs/results/04_extended/paired_savings.png)

For each pair we calculate `100 × (1 − test time / baseline time)` before averaging. Negative values indicate a slowdown. At 3% on LeNet-5, Adaptive MURE won five of six pairs. One 17.53% slowdown pulled the mean below zero. Only two training seeds were used, with three timing repetitions per seed. These measurements do not establish a general speedup.

**Output agreement.** The [main audit](docs/results/04_extended/validation.json) recorded zero class differences across 142,560,000 comparisons and zero disagreements in 14,256 probability-array hash comparisons. It also found identical killed-mutant sets and mutation scores. Both MURE variants were compared with Vanilla on 2,376 mutants × 10,000 test images × 3 rounds. The same images occur repeatedly.

**中文速读** · 运行 `python run.py check` 即可离线核对公开记录。01 是原论文部分复现，02 是独立的早期 1% 对照，03 是两个手选分组的诊断，04 是正式的 108 次计时。四批数据分别统计。[发布附件](docs/artifacts.md)提供原始模型、变异体存档和全部有效执行的类别预测数组。

## 1. Set up the environment

```bash
git clone https://github.com/hu907958184-source/MURE-Repro-Improvement.git
cd MURE-Repro-Improvement
python --version
python run.py check
```

For inference and training, the recorded environment was Windows CPU, Python 3.9.13, TensorFlow CPU 2.11.0, Keras 2.11.0 and NumPy 1.23.5. The runners use 4 intra-op threads, 2 inter-op threads and 4 OpenMP threads, with GPU and oneDNN disabled. To match the historical environment, use an isolated Python 3.9 installation. These older packages should only be used with trusted inputs.

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
python run.py env
```

On a compatible POSIX system, create the environment with `python3.9 -m venv .venv` and activate it with `source .venv/bin/activate`. The [requirements](requirements.txt) record the six direct version pins. `env` reports any differences in installed package metadata. Hardware, package builds and operating conditions affect timing.

## 2. Data and smoke test

The [public checks](scripts/verify.py) verify file integrity, compare retained log entries and output fingerprints, reconstruct paired savings and inspect all four batches separately. A successful check prints the six adaptive comparisons and ends with `PASS`. For an independent comparison of individual class labels, use [the separate prediction package](docs/artifacts.md).

For a data-dependent smoke test, download [Keras MNIST](https://keras.io/api/datasets/mnist/) and preview the workload without training. The downloader verifies size and SHA-256, and reuses an existing matching file.

```bash
python scripts/fetch_mnist.py
python run.py prepare 01 --inputs local-inputs --output work/01
python work/01/run_grid.py
```

The preview lists counts of **4 training jobs, 12 generation jobs and 72 test executions**. Every preparation command requires a new output directory. Use a different directory for a second attempt.

## 3. Run the experiments

For the **main comparison with the original inputs**, fetch the verified Keras data and the six [input archives](docs/artifacts.md). They supply four saved models and twelve sets of mutants. Missing or changed files stop preparation. Use trusted files only because the upstream tester loads pickle data.

```bash
python scripts/fetch_mnist.py
python scripts/artifacts.py inputs --download
python run.py prepare 04 --inputs local-inputs --output work/04 --check-only
python run.py prepare 04 --inputs local-inputs --output work/04
python work/04/index_inputs.py
python work/04/run_all.py
python work/04/analyze.py
python work/04/sensitivity.py
```

The [recorded schedule](configs/04_extended/schedule.json) rotates method order over three rounds. Run the scripts sequentially, without `-O`. The [full run guide](docs/experiments.md) provides separate commands for fresh training, the early comparison and the forced-route diagnostic. A fresh training run produces independent measurements. The original RQ2 grid can also be tested with [saved weights and mutants](docs/experiments.md). Full floating-point probability matrices were never retained.

## 4. Expected outputs and runtime

For batch 04, `work/04/results/` receives individual run records, probability digests and predicted labels. `logs/` and `run_status.json` track progress in that workspace. Analysis writes CSV and JSON files into `work/04/analysis/`. Published results stay under `docs/results/`.

| Recorded batch | Timed scope | Sum of measured seconds | Evidence |
|---|---|---:|---|
| 01 | 36 pairs of whole tests | 6,409.36 | [Comparison records](docs/results/01_rq2/comparisons.jsonl) |
| 02 | 12 triples at 1% | 2,567.89 | [Completion logs](docs/results/02_initial/completions.jsonl) |
| 03 | 6 forced-route pairs | 167.98 | [Completion logs](docs/results/03_groups/completions.jsonl) |
| 04 | 36 triples across three ratios | 11,838.38 | [Completion logs](docs/results/04_extended/completions.jsonl) · [Recovery record](docs/results/04_extended/recovery.json) |

The main series took about 3 h 17 min of measured test time. The 5 h 35 min start-to-finish interval includes a suspension, replacements and process overhead. The [sensitivity analysis](docs/results/04_extended/sensitivity.csv) leaves all valid rounds in the primary results. See [measurement limits](docs/evidence.md) for the two sign changes and the group-level counterexample.

## 5. Project layout and sources

| Path | Contents |
|---|---|
| [run.py](run.py) · [requirements.txt](requirements.txt) | Offline checks, version report and workspace preparation |
| [configs/](configs/) | Input manifests, [release checksums](configs/release.csv) and the 108-entry schedule |
| [docs/artifacts.md](docs/artifacts.md) | How to download, verify and use the original checkpoints, mutants and predicted classes |
| [sources/original/](sources/original/) | Seven files from the authors’ source tree |
| [sources/adaptive/](sources/adaptive/) | Experimental variant with cache selection and timing instrumentation |
| [scripts/](scripts/) | Experiment runners, analysis, verification and input preparation |
| [docs/results/](docs/results/) | Four experiment batches, selected logs and figures, plus a separate Mac trial |
| [docs/sources.md](docs/sources.md) · [sources/CC0-1.0.txt](sources/CC0-1.0.txt) | Provenance, upstream license and reuse boundaries |
| [SHA256SUMS](SHA256SUMS) | SHA-256 checksums for the other tracked files |

## Experiment index

1. [01 · Original RQ2](docs/results/01_rq2/) — Vanilla and Original MURE at 1%, 3% and 5%.
2. [02 · Initial comparison](docs/results/02_initial/) — separate three-method 1% experiment and [runtime chart](docs/results/02_initial/runtimes.png).
3. [03 · Group diagnostic](docs/results/03_groups/) — two selected FCNN groups, full versus cached execution.
4. [04 · Main experiment](docs/results/04_extended/) — three methods at all three ratios, [prediction checks](docs/results/04_extended/prediction_checks.csv) and [first-round sensitivity](docs/results/04_extended/sensitivity.csv).

### Preliminary Mac trial

The [Mac trial log](docs/results/06_preliminary_mac/Mac_Trial_Results.csv) covers one FCNN on MNIST at 5% with seed 42. Each method ran once on the same 160 mutants.

| Method | Time (s) | Group (0,) · 158 mutants | Group (1,) · 2 mutants |
|---|---:|---|---|
| Vanilla | 26.205 | Full | Full |
| Original MURE (all groups cached) | 27.164 | Cache | Cache |
| Adaptive MURE | 26.303 | Full | Cache |

The trial illustrates which route the rule selected. We excluded these three timings from batches 01 to 04, the 228 archived executions and all reported averages. Batch 03 compares both routes on two different groups.
