# Reproducing the experiments

[Overview](../README.md) · [What the measurements mean](evidence.md) · [Sources and licenses](sources.md)

Use the repository root as your working directory. Run the preparation step once for each new workspace. The Python runners resolve their inputs and outputs relative to the prepared script locations. The analysis scripts use assertions, so leave Python optimization disabled.

## What is available

- The repository includes both tester snapshots, the archived experiment and analysis scripts, input checksums, the main schedule and public results.
- `python run.py check` verifies the public records offline. It does not run a model.
- The [separate release](artifacts.md) provides the original four trained models, twelve generation-0 mutant archives and recorded predicted classes. Fresh training is possible as a separate experiment.
- Only load files from a trusted source. Upstream mutation code deserializes Python pickle data from archives. Checksums establish file identity relative to a trusted manifest. They do not make arbitrary model files safe.

For any saved-input batch, first install the corresponding release files and download MNIST. For only the 1% studies, replace `inputs` with `02` or `03` to fetch a smaller subset. The [artifact guide](artifacts.md) covers offline installation.

```bash
python scripts/fetch_mnist.py
python scripts/artifacts.py inputs --download
```

## Local input layout

```text
local-inputs/
  data/mnist.npz
  results/
    fcnn-mnist/
      seed_42/
        model.keras
        generation_00/
          ratio_01/
            generation.json
            mutants.tar.gz
          ratio_03/  (same two files)
          ratio_05/  (same two files)
      seed_43/       (same layout)
    lenet5-mnist/    (same two seeds)
```

A local `training.json` next to each model is required only when using the new-training option. The [02 manifest](../configs/02_initial/setup_manifest.json) covers the four 1% archives. The [04 manifest](../configs/04_extended/setup_manifest.json) covers all twelve. Stage 03 uses only the FCNN 1% archive for seed 42.

`run.py prepare` verifies the MNIST file and implementation hashes before copying. For historical inputs it also verifies the model and archive digests, and checks the batch metadata in each `generation.json`. It refuses an existing output path. Add `--check-only` to any preparation command to run the same preflight without copying. Keep local runs under the ignored `work/` directory and avoid committing logs or models.

## 01 · Test the saved RQ2 grid

```bash
python run.py prepare 01 --saved --inputs local-inputs --output work/01-saved
python work/01-saved/run_grid.py --saved
python work/01-saved/run_grid.py --saved --execute
```

The second command verifies all four models, twelve archives and MNIST before previewing 72 tests with no training or generation. The last command executes the paired tests in new processes. Results go to `work/01-saved/local_results.csv`. Only run the last command if you intend to retime inference. This wrapper never replaces old test results.

## 01 · Generate a fresh RQ2 grid

The following steps require [the historical Python environment](../README.md#1-set-up-the-environment) for training. If the README smoke test has already created `work/01`, skip the first two commands.

```bash
python scripts/fetch_mnist.py
python run.py prepare 01 --inputs local-inputs --output work/01
python work/01/run_grid.py
python work/01/run_grid.py --execute
```

The preview is free of training and inference. The final command is expensive. The added [grid runner](../scripts/01_rq2/run_grid.py) calls the archived [experiment driver](../scripts/01_rq2/run_experiment.py) in fresh processes. It trains each architecture for 100 epochs using seeds 42 and 43, creates one mutant archive per seed and ratio, and times Vanilla and Original MURE three times per archive. A new run writes `work/01/local_results.csv` and detailed results under `work/01/results/`. This is a new schedule for the same grid. It makes no claim to reproduce historical process order or elapsed times.

Use a fresh workspace if the grid stops with partial results. The grid runner refuses to overwrite an existing `results/` directory. For a single new trial, choose a separate workspace and use the driver's `--help` to inspect the train, generate and test tasks.

## 02 · Early comparison at 1%

```bash
python run.py prepare 02 --inputs local-inputs --output work/02
python work/02/run_all.py
python work/02/analyze_results.py
```

The [02 runner](../scripts/02_initial/run_all.py) makes 36 test executions with balanced method order. For a single execution first, pass `--max-new 1` to `run_all.py`. Running the same script without that option then completes the schedule. The analyzer reads the saved predictions and writes `work/02/analysis/`.

## 03 · Forced routes in two FCNN groups

```bash
python run.py prepare 03 --inputs local-inputs --output work/03
python work/03/diagnostic/run_all_groups.py
python work/03/diagnostic/analyze_groups.py
```

The preparation step creates a sibling `rq1_three_methods/` input directory expected by the [original diagnostic script](../scripts/03_groups/run_group.py). This legacy path refers to the local three-method experiment. It does not imply reproduction of the paper’s RQ1. The diagnostic checks for the original groups of 72 and 44 mutants. Freshly generated inputs can change group membership, so the new-input option is disabled here.

## 04 · Main comparison at 1%, 3% and 5%

```bash
python run.py prepare 04 --inputs local-inputs --output work/04
python work/04/index_inputs.py
python work/04/run_all.py
python work/04/analyze.py
python work/04/sensitivity.py
```

The indexer validates the input files and records mutation locations. The [runner](../scripts/04_extended/run_all.py) schedules 108 executions and saves separate logs. Repeating `run_all.py` in the same prepared directory verifies completed file digests before skipping them. Do not run two copies concurrently. Inspect interruptions individually. A timer spanning a long suspension can still leave a technically complete file.

The [analyzer](../scripts/04_extended/analyze.py) writes summary tables, per-archive decisions, paired timings and checks to `work/04/analysis/`. Then [sensitivity.py](../scripts/04_extended/sensitivity.py) adds `by_round.csv` and `sensitivity.csv`. The recorded design expects 160 FCNN and 236 LeNet-5 mutants in each archive.

## Using fresh inputs in 02 or 04

After the full 01 grid has finished, choose the relevant preparation command below. Run that batch’s remaining commands in its new directory, replacing `work/02` or `work/04` with `work/fresh02` or `work/fresh04`.

```bash
python run.py prepare 02 --inputs work/01 --output work/fresh02 --new-inputs
python run.py prepare 04 --inputs work/01 --output work/fresh04 --new-inputs
```

This mode checks the new training and generation metadata and the actual input bytes. It writes a new manifest inside the output directory. Published manifests and archived results remain unchanged. Hardware and library versions can change the trained parameters, which mutants pass filtering and the resulting timing. Keep independent experiments separate.

## Optional checks with local runner output

For the **deduplicated release** use `python scripts/check_predictions.py` as described in [the artifact guide](artifacts.md). The following commands instead expect separate directories in the original runners’ layout.

With NumPy installed and the corresponding original result directories available locally, these commands rebuild the published [fingerprints](evidence.md#what-the-fingerprints-cover). Substitute the directories holding each batch’s `results/`. Batch 04 also needs `run_status.json` and either per-run NPZs or its hash-indexed `predictions/` directory.

```bash
python scripts/fingerprints.py 02 work/02
python scripts/fingerprints.py 03 work/03/diagnostic
python scripts/fingerprints.py 04 work/04
```

Specify `--export new.csv` to create fingerprints for a new batch without comparing them with the historical fingerprints. The script refuses to overwrite an existing export. Only use trusted local archives.
