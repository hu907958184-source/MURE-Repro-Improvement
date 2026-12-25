# Reading and checking the evidence

[Overview](../README.md) · [Run guide](experiments.md) · [Sources](sources.md)

## Four separate experiments

The datasets reuse models or inputs. Pooling timings across batches would mix different experimental conditions. The [01 pair records](results/01_rq2/comparisons.jsonl) and [per-run CSV](results/01_rq2/per_run.csv) come from the historical MNIST reproduction. An incomplete multi-dataset trial and preliminary one-off tests are outside these results.

| Batch | Pairing and denominator | Recorded class checks | Differences |
|---|---|---:|---:|
| [01](results/01_rq2/) | 2,376 mutants × 10,000 images × 3 rounds, Original MURE vs. Vanilla | 71,280,000 | 0 |
| [02](results/02_initial/) | 792 mutants × 10,000 images × 3 rounds × 2 comparisons with Vanilla | 47,520,000 | 0 |
| [03](results/03_groups/) | (72 + 44) mutants × 10,000 images × 3 rounds, cached vs. full | 3,480,000 | 0 |
| [04](results/04_extended/) | 2,376 mutants × 10,000 images × 3 rounds × 2 comparisons with Vanilla | 142,560,000 | 0 |

An individual comparison has one mutant ID, one image index and one method pair in a particular run. There are only 10,000 distinct test images. Repetition indices start at 0 for 01 and at 1 for the other batches. The [main schedule](../configs/04_extended/schedule.json) balances method positions within each model, seed and ratio.

## Timing and scores

- Vanilla runs the entire network for each mutant. Original MURE computes shared activations once per group. Adaptive MURE selects a route before preparing the cache.
- For the main experiment, `elapsed_s` runs from tester construction through mutation testing, including the original-model pass, grouping where applicable, cache setup, mutant processing and prediction capture. Loading inputs, writing results and post-run checks are outside the timed interval. Per-process `wall_s` is wider. The [validation record](results/04_extended/validation.json) uses `wall_s` for the span of the entire experiment, including interruptions.
- For baseline B and method X, each paired saving is `100 × (1 − T_X / T_B)`. Summaries average the six percentages over two training seeds and three repetitions per seed. The median, positive count and sample standard deviation use those same observations. Dividing two mean runtimes can give a different estimate.
- A mutant is killed if it misclassifies an image that the original model classifies correctly. Classic is the number of killed mutants divided by all tested mutants. DeepMutation counts the distinct true classes that kill each mutant, sums those counts and divides by `10 × number of mutants`.
- The [early 1% timings](results/02_initial/summary.csv) show mean reductions of 0.18 s for FCNN and 0.64 s for LeNet-5 relative to Original MURE. The [observed ranges overlap](results/02_initial/runtimes.png). The main series measured 1% again.

## The adaptive rule and its counterexample

For a single shared prefix made only of Flatten and Dense layers, let N be group size, P the sum of input width × output width over its Dense layers and A the number of elements in the activation for one sample. The [tester](../sources/adaptive/mt/memo/memoized_mutation_testing.py) selects caching when `P + (N + 1)A < NP`. An empty prefix takes the full path. Prefixes containing convolutions follow the default cache path. LeNet-5 gains therefore cannot be attributed solely to the dense-layer rule.

In the [forced-route experiment](results/03_groups/group_pairs.csv), the two groups were selected manually from FCNN at 1%, seed 42. Boundary is the zero-based index of the final shared layer. Each route ran in a fresh process three times. The [group timers](results/03_groups/group_times.csv) include cache setup and group execution with prediction capture, excluding tester initialization and archive opening. Do not add these to whole-test times.

| Boundary | Mutants | Automatic choice | Full mean (s) | Cached mean (s) | Full − cached (s) |
|---|---:|---|---:|---:|---:|
| 0, Flatten only | 72 | Full | 17.750 | 17.456 | +0.294 |
| 2, two shared Dense layers | 44 | Cache | 10.784 | 10.003 | +0.781 |

Caching was faster on average in both cases. The rule missed the first opportunity. These two selected examples cannot estimate its overall success rate. In 04, [routes.csv](results/04_extended/routes.csv) counts each archive once. There are 37 groups within the twelve archives, observed three times in the 111 [decision rows](results/04_extended/group_decisions.csv). The `cache` and `full` totals count mutants assigned to each route.

## Interruptions and first-round sensitivity

A suspension affected measurement 12 and the next process stopped partway through. The entire affected triple was rerun in the same order and measurement 13 was restarted. The [recovery extract](results/04_extended/recovery.json) keeps the scheduler’s explanation and the three superseded times separately. The archival backup path in that record refers to the full local evidence. Only the replacement observations enter the 108 valid rows.

All three valid rounds remain in the primary analysis. The post hoc [sensitivity check](results/04_extended/sensitivity.csv) compares the six-pair mean with the four-pair mean over rounds 2 and 3. FCNN at 5% changed from −6.71% to +1.92% and LeNet-5 at 3% from −2.50% to +0.40% against Original MURE. A power-state change was noted during round 1. Hardware, power and system load were not controlled independently, so the cause of these changes remains uncertain.

## What the fingerprints cover

Each `completions.jsonl` contains the original log basename and the parsed final `COMPLETE` payload. Only completion records are retained. The 01 JSONL file collects the 36 comparison JSON objects. CSV and summary JSON files retain the recorded values. Published [02](results/02_initial/fingerprints.csv), [03](results/03_groups/fingerprints.csv) and [04](results/04_extended/fingerprints.csv) fingerprints were calculated after the experiments using [this script](../scripts/fingerprints.py).

1. Hash each mutant’s 10,000 predicted class bytes in image order and hash the resulting ID-to-digest map.
2. Hash the sorted list of killed IDs. When available, hash the complete per-mutant probability audit map. The diagnostic lacks that map and leaves the field empty.
3. For maps and lists use SHA-256 over sorted-key, compact ASCII JSON. The [04 run CSV](results/04_extended/runs.csv) also records NPZ file hashes. Container order can differ even if predictions agree by ID.

The public [checker](../scripts/verify.py) compares these fingerprints within matched sets and recomputes statistics from the published rows. The [prediction release](artifacts.md) now supplies the original class arrays. The [comparison script](../scripts/check_predictions.py) verifies the recorded counts from individual predictions. As a release check, the saved 02, 03 and 04 arrays were reanalyzed with the archived scripts. The results agreed to within 10⁻¹⁰ in the numeric fields, including standard deviations and totals subject to floating-point rounding. Batch 01 was checked against the 36 recorded comparisons and all 72 recovered sets of predicted labels. No models were retrained for this release.
