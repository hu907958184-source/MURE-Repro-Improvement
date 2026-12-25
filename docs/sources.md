# Sources, code provenance and reuse

[Overview](../README.md) · [Reproduction guide](experiments.md) · [Evidence guide](evidence.md)

## Primary sources

1. A. Ghanbari, B. Greenman, S. Tavakkol and S. Ahmed (2026). [*Provably Lossless Acceleration of DNN Mutation Testing via Memoization*](https://doi.org/10.1145/3832252). Proceedings of the ACM on Software Engineering 3, ISSTA, Article ISSTA161. Sections 5.2–5.5 describe the time-saving metric, experimental setup and RQ2.
2. Ghanbari et al. [Replication package, version 1](https://doi.org/10.5281/zenodo.21447443). The authors’ artifact contains their original study. Our local timings are a separate data source.
3. [Upstream Mure source](https://github.com/ali-ghanbari/mure/tree/d11affaa708aef867d8b7a8dfc99999d807909e9/src) at commit `d11affaa708aef867d8b7a8dfc99999d807909e9`. The [original RQ2 data](https://github.com/ali-ghanbari/mure/tree/d11affaa708aef867d8b7a8dfc99999d807909e9/experiments/measurements/rq2) provide the authors’ comparison.
4. [Keras MNIST documentation](https://keras.io/api/datasets/mnist/) describes the split, labels and licensing. The optional downloader uses the [Keras-hosted MNIST file](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) and verifies the digest in the input manifest.
5. L. Ma et al. (2018). [*DeepMutation: Mutation Testing of Deep Learning Systems*](https://doi.org/10.1109/ISSRE.2018.00021). IEEE ISSRE, pp. 100–111.

## Which code changed?

| Location | Origin and scope |
|---|---|
| [sources/original/](../sources/original/) | Seven upstream Python files. The Git blob IDs match the pinned commit. See the [archived provenance](../sources/provenance.json). |
| [sources/adaptive/](../sources/adaptive/) | The same six shared files and a [modified memoized tester](../sources/adaptive/mt/memo/memoized_mutation_testing.py). It adds route selection, a full-execution path and group timing. Compare with the [original tester](../sources/original/mt/memo/memoized_mutation_testing.py). |
| [scripts/01_rq2/](../scripts/01_rq2/) | The locally adapted data, training, generation, testing and comparison drivers. The original driver supports other datasets. This project uses only MNIST. The grid wrapper was added for this release. |
| [scripts/02_initial/](../scripts/02_initial/) · [scripts/03_groups/](../scripts/03_groups/) · [scripts/04_extended/](../scripts/04_extended/) | Retained local runners and analyzers. The [04 manifest](../configs/04_extended/setup_manifest.json) records both complete source snapshots, also used by 02. |
| [run.py](../run.py) · [scripts/verify.py](../scripts/verify.py) · [scripts/fingerprints.py](../scripts/fingerprints.py) · [scripts/fetch_mnist.py](../scripts/fetch_mnist.py) | Public-release helpers for portable setup, download and verification. They replace machine-specific preparation or packaging steps and were added after the measurements. |

The [results](results/) contain only local measurements, selected run records and derived checks. The two charts are the original experiment charts. No figure from the paper, course manuscript or third-party trial is included. ChatGPT assisted with experiment scripting, verification, documentation and repository preparation.

The tagged experiment assets use the exact checkpoint and archive hashes in the [input manifest](../configs/04_extended/setup_manifest.json). They are independent of the upstream authors’ own models and results. The [installer](../scripts/artifacts.py) and [prediction comparison](../scripts/check_predictions.py) were added after measurement. The recorded timings and model inputs are unchanged.

### Source versions

We removed ten comment lines from the adaptive tester after the experiments. Its executable code is unchanged. The [02](../configs/02_initial/setup_manifest.json) and [04](../configs/04_extended/setup_manifest.json) setup manifests now identify the file used for new runs. Historical run records retain the SHA-256 of the [tester used for measurement](https://github.com/hu907958184-source/MURE-Repro-Improvement/blob/5915670c2938853ff458ed5d17101e2571d9ecbb/sources/adaptive/mt/memo/memoized_mutation_testing.py).

## Reuse boundaries

The upstream project provides [CC0 1.0 Universal](https://github.com/ali-ghanbari/mure/blob/d11affaa708aef867d8b7a8dfc99999d807909e9/LICENSE). Its [original license text](../sources/CC0-1.0.txt) is retained verbatim. The upstream dedication covers the authors’ contributions. This repository does not apply a new blanket license to local code, measurements, figures or documentation. Consult the rights holders for reuse beyond applicable permissions.

The original paper, linked artifacts, MNIST and third-party libraries retain their respective terms. The [separate project release](artifacts.md) provides locally trained weights, generated mutants, predicted classes and saved probability digests. These files remain subject to applicable rights. No raw MNIST images or ground-truth label files are redistributed. Cite the primary paper and the relevant artifacts when reporting a comparison. For these local results, also identify the batch, baseline and Git revision used.
