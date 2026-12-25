# Saved MNIST experiments

[Overview](../README.md) · [Experiment evidence v1](https://github.com/hu907958184-source/MURE-Repro-Improvement/releases/tag/experiment-evidence-v1) · [Archive hashes](../configs/release.csv) · [Run guide](experiments.md)

**Source and data versions.** The [`experiment-evidence-v1` release](https://github.com/hu907958184-source/MURE-Repro-Improvement/releases/tag/experiment-evidence-v1) targets the original [results commit `71590bc`](https://github.com/hu907958184-source/MURE-Repro-Improvement/commit/71590bccd3d412ce1dbaf6b611ffc8610c4eae5c). Its automatic source archives predate these installation and verification tools. Use the [main branch](https://github.com/hu907958184-source/MURE-Repro-Improvement/tree/main) for code and run commands from its project root.

**Availability.** All nine files are public under [Experiment evidence v1](https://github.com/hu907958184-source/MURE-Repro-Improvement/releases/tag/experiment-evidence-v1). The seven ZIPs total **418,065,603 bytes**. The other two files are `MURE-files.csv` and `MURE-SHA256SUMS.txt`. You can check the published summaries offline with `python run.py check` without downloading the archives. If you only want to check predictions, download just the 20.48 MB prediction archive.

## 1. Check all recorded predictions

Use Python 3.9 with NumPy 1.23.5, or a newer Python with a compatible NumPy. This check needs neither TensorFlow nor the MNIST images. In an environment without NumPy, first run `python -m pip install numpy`.

```bash
python run.py check
python scripts/artifacts.py predictions --download
python scripts/check_predictions.py
```

The first command checks the published tables. The second verifies and installs the original NPZ payloads. The third aligns mutant IDs, compares each class vector at the same image indices and checks the available probability digests and score records. Use `python scripts/check_predictions.py --batch 04` to inspect just the main comparison.

| Batch | Executions | Matched comparisons | Class comparisons | Class differences | Probability-array hash comparisons |
|---|---:|---:|---:|---:|---:|
| 01 · Original RQ2 | 72 | 36 | 71,280,000 | 0 | 7,128 |
| 02 · Early 1% | 36 | 24 | 47,520,000 | 0 | 4,752 |
| 03 · Two forced-route groups | 12 | 6 | 3,480,000 | 0 | Unavailable |
| 04 · Main three-method study | 108 | 72 | 142,560,000 | 0 | 14,256 |

The two three-method studies compare each MURE variant with Vanilla. These counts include repeated evaluations of the same 10,000 test images. The [evidence guide](evidence.md) explains each denominator.

### How the prediction files are organized

- `evidence/runs.csv` maps every retained execution to a run record, an NPZ digest and, when available, a probability-audit file digest. There are 228 rows. Identical bytes are stored once across batches.
- `evidence/npz/<sha256>.npz` stores the **25 distinct original containers**. Each key is a mutant ID and each array contains 10,000 predicted classes as unsigned 8-bit integers in test order. The original files have not been re-encoded. Identical predictions can occur in differently ordered containers.
- `evidence/probability-audits/` holds 23 distinct original JSON files with a digest, shape and data type for each mutant’s probability matrix. The matrices themselves were not retained. Batch 03 has class arrays only. Killed-mutant IDs were recorded for 02–04. Batch 01 supplies the two mutation scores and per-mutant probability hashes.
- `evidence/records/` contains the recorded run JSONs. The machine platform field was removed from 02 and 04. All recorded numerical results were retained. `evidence/excluded.csv` maps the three superseded runs to existing NPZs. They do not enter the 228-row index. The interrupted next attempt left no complete prediction file. See the [recovery note](results/04_extended/recovery.json).

## 2. Use the original weights and mutants

Install the [recorded environment](../README.md#1-set-up-the-environment) before running neural networks. Only fetch trusted releases. The Keras checkpoints use the HDF5 format. Upstream MURE uses pickle to load mutant data. Verify the checksums before loading these files and keep the historical runtime isolated.

```bash
python scripts/fetch_mnist.py
python scripts/artifacts.py inputs --download
python run.py prepare 04 --inputs local-inputs --output work/04 --check-only
```

The first command downloads the official Keras MNIST file separately and verifies its SHA-256. The second installs the original four models and twelve mutant archives. The last step validates the main experiment inputs without starting inference. Use the [batch commands](experiments.md) for actual testing. The saved-input option for 01 skips all training and generation.

| Asset | Payload for both seeds, 42 and 43 | Size in bytes |
|---|---|---:|
| `mure-fcnn-01pct.zip` | FCNN models, training records and 1% mutants | 54,861,692 |
| `mure-fcnn-03pct.zip` | FCNN 3% mutants | 53,737,475 |
| `mure-fcnn-05pct.zip` | FCNN 5% mutants | 53,334,260 |
| `mure-lenet5-01pct.zip` | LeNet-5 models, training records and 1% mutants | 79,533,734 |
| `mure-lenet5-03pct.zip` | LeNet-5 3% mutants | 78,224,009 |
| `mure-lenet5-05pct.zip` | LeNet-5 5% mutants | 77,893,249 |
| `mure-predictions.zip` | Recorded outputs for all four batches | 20,481,184 |

For a smaller download replace `inputs` with `02` to obtain both 1% packages or `03` to obtain the FCNN 1% package. Both 01 and 04 use all six input packages. Each mutant archive includes its companion `generation.json`. The 12 archives contain 2,376 mutants. A single checkpoint serves all ratios for its model and seed.

## 3. Manual download and integrity checks

If downloading through a browser, put the desired ZIPs in `release-assets/` and omit `--download`. To use a different folder, pass `--assets path/to/downloads`. For example, verify the prediction package without installing it, then install it.

```bash
python scripts/artifacts.py predictions --check-only
python scripts/artifacts.py predictions
python scripts/check_predictions.py
```

The installer checks each complete ZIP against [configs/release.csv](../configs/release.csv), then checks each payload against its embedded `MANIFEST.csv`. Matching files are reused and conflicting files are left untouched. `MURE-SHA256SUMS.txt` lists the seven outer hashes. `MURE-files.csv` enumerates all 328 ZIP entries, including the per-package readme and manifest. Keep downloads, extracted files and rerun output outside version control.

## Provenance and limits

The archived MNIST Part A experiment supplies the model files, generation records, mutation archives and 01 predictions. All 16 model and archive hashes match the pre-existing [04 manifest](../configs/04_extended/setup_manifest.json). All 36 historical comparison records match the 01 results already published. The early, diagnostic and main experiment evidence supplies 02, 03 and 04 outputs respectively. These are local experiments. See [sources and terms](sources.md) for the authors’ separate code and reference data.

The release check verified the original payloads, loaded the saved class vectors, checked all four workspace preparations and reconstructed the mutation-point index. No training or timing was repeated. The same inputs allow another test run, but elapsed times depend on the runtime and hardware.
