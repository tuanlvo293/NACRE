# NACRE

NACRE (Normal-Anchored Chart Reconstruction for Explanations) generates counterfactuals for tabular anomaly detectors. It fits bounded local charts to normal training observations and reconstructs search proposals through nearby charts before evaluating them.

This repository accompanies *Beyond the Decision Boundary: Explaining Anomaly Detectors through Counterfactuals* by Long Tuan Vo, Minh Tri Doan, Thai Xuan Khoa Hoang, and Thu Nguyen. It reproduces the main NACRE evaluation on the paper's 20 datasets.

## Installation

Use Python 3.12. The benchmark runs on CPU.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run the benchmark

Run the following command from the repository root.

```bash
python run.py --workers 4 --check-reference
```

The full run covers 20 datasets, three anomaly detectors, and optimizer seeds 42–46. It executes 300 dataset–detector–seed tasks. Increase or decrease `--workers` to suit the available CPUs and RAM. Each task limits native numerical-library threads to one.

To run a smaller case first:

```bash
python run.py --datasets Glass --detectors IForest --seeds 42 --output results/glass --check-reference
```

Use a fresh output path for each additional run. Run `python run.py --help` for the supported datasets and flags.

## Data and protocol

The prepared NumPy files, normal splits, and selected queries are included. The data manifest records the source and SHA-256 of each input. Dataset names below match the command-line arguments.

| Group | Datasets |
| --- | --- |
| UCI minority-class datasets | BreastCancer, Dermatology, Glass, Ionosphere, Optdigits, Shuttle, Sonar, StatlogHeart, Vertebral, Yeast |
| ADBench datasets | Pima, Vowels, SteelPlatesFaults, Cardiotocography, Satimage-2, Pendigits, Lymphography, WBC, Stamps, Wilt |

The UCI group treats the least frequent source class as anomalous. The ADBench group uses the supplied binary labels. Both groups use the stored 80/20 splits of normal observations for fitting and evaluation. Standardization uses the fit-normal data. For each dataset and detector, up to ten labeled anomalies flagged by the detector are selected in decreasing anomaly-score order. The full benchmark contains 501 anomaly–detector queries and 2,505 query runs.

| Explained detector | Configuration |
| --- | --- |
| LOF | Novelty mode, 20 neighbors, contamination 0.05 |
| IForest | 100 trees, contamination 0.05, seed 42 |
| OCSVM | RBF kernel, gamma `scale`, nu 0.05 |

NACRE uses 40 neighbors for local chart fitting and the KNN term, up to three local principal directions, and eight candidate anchors. The fixed search uses 100 candidates, 100 generations, and ten elites. Five distinct counterfactuals are requested per query.

## Metrics and outputs

| Metric | Definition |
| --- | --- |
| Density ↓ | LOF score using ten neighbors in the fit-normal reference set |
| Distance ↓ | Euclidean distance in standardized feature space to the fit-normal source-class centroid nearest the query. The binary-labeled ADBench datasets have one fit-normal centroid. |
| RMS ↓ | Root mean square residual from local PCA on the 20 nearest held-out normal points, retaining up to three principal directions |
| Validity ↑ | Number of distinct counterfactuals accepted by the explained detector divided by five |
| Normality ↑ | Fraction of valid counterfactuals accepted by a separate detector fitted on the held-out normals |

The held-out detector is OCSVM for explained IForest, and IForest with 200 trees and seed 1701 for explained LOF or OCSVM. The four quality metrics condition on valid outputs. When a query run has zero valid outputs, its Validity is zero and its quality scores are undefined.

| File | Contents |
| --- | --- |
| `results/query_metrics.csv` | Five metrics and output counts for each query and seed |
| `results/summary.csv` | Mean, sample SD, and score coverage for each dataset and metric |
| `reference/query_metrics.csv` | Query-level scores used in the paper |
| `reference/summary.csv` | Dataset and overall summaries of those reference scores |

Run scores are averaged over defined seeds within each anomaly–detector query. Each dataset's mean and sample SD are computed over its query scores. The **Overall** row gives the mean and sample SD over the dataset means, with equal weight per dataset.

| Overall | Mean ± SD |
| --- | ---: |
| Density | 0.956 ± 0.076 |
| Distance | 2.988 ± 1.615 |
| RMS | 0.135 ± 0.089 |
| Validity | 1.000 ± 0.000 |
| Normality | 0.992 ± 0.037 |

With `--check-reference`, the runner checks the output counts and all five query-run metrics against the corresponding reference rows. The comparison allows small floating-point differences. Changes in numerical libraries or hardware can affect nearest-neighbor ties and the search trajectory, so use the pinned versions when reproducing the results.

## Repository layout

```text
run.py               Benchmark command line
nacre/model.py       NACRE estimator and candidate reconstruction
nacre/charts.py      Local chart fitting and anchor selection
nacre/optimizer.py   Genetic search, objective, and local PCA residuals
nacre/experiment.py  Detectors, metrics, and aggregation
data/                Prepared datasets, protocol files, and source manifest
reference/           Paper results for comparison
```

## Data sources

The UCI dataset records, DOI links, and download sources are listed in [data/manifest.json](data/manifest.json). The working copies contain the original numerical features and labels arranged in the row order used by the benchmark. Preparation details for the UCI datasets are listed in [data/uci_datasets.csv](data/uci_datasets.csv).

The ADBench inputs are the classical tabular files distributed by [ADBench](https://github.com/Minqi824/ADBench). See Han et al., [*ADBench: Anomaly Detection Benchmark*](https://proceedings.neurips.cc/paper_files/paper/2022/hash/cf93972b116ca5268827d575f2cc226b-Abstract-Datasets_and_Benchmarks.html), NeurIPS 2022. The upstream repository notice is in [data/ADBench-LICENSE.txt](data/ADBench-LICENSE.txt). See the linked dataset sources for their attribution and reuse terms.
