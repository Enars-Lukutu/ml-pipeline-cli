# ml-pipeline-cli

> A unified machine learning command-line tool: classification, regression, clustering, anomaly detection and dimensionality reduction, with scikit-learn, XGBoost and PyTorch. Demoed on **Iris** and **Telco Customer Churn**.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-%E2%9C%93-orange)
![PyTorch](https://img.shields.io/badge/PyTorch-%E2%9C%93-red)
![License](https://img.shields.io/badge/license-MIT-green)

<!-- Add a screenshot of the anomaly detection window here -->
<!-- ![Anomaly detection](docs/anomalies.png) -->

## Why this project

Running a quick ML experiment usually means rewriting the same boilerplate: load data, drop IDs, encode, scale, split, fit, evaluate. This tool does it with **one command**, compares several models side by side, and handles the usual traps (identifier columns, numbers stored as text, data leakage).

## Features

- **Five tasks, one entry point**: `classification`, `regression`, `segmentation`, `anomaly_detection`, `dimension_reduction`.
- **Model comparison**: `--model_name all` runs every eligible algorithm and prints a results table.
- **Leak-free preprocessing**: imputation, encoding and scaling are fitted on the training split only.
- **Automatic data cleaning**:
  - identifier columns (`Id`, `customerID`) are detected and dropped;
  - numeric values stored as text (e.g. `TotalCharges`) are converted;
  - files are read by **content**, not extension (the Telco `.xls` is actually a CSV).
- **Imbalance-aware metrics** on churn data: *Recall Yes* and a confusion matrix, not accuracy alone.
- **Hyperparameter helpers**: `--tune` (grid search for KNN) and `--estimate_k` (silhouette-based K for KMeans).
- **Single-sample prediction**: `--predict_sample` predicts the class of one new observation.
- **Readable output**: tables and colours via `rich`, anomaly scatter plots in a single window.

## Supported models

| Task | Models |
|---|---|
| Classification / Regression | KNN, SVM, Decision Tree, Random Forest, XGBoost, MLP (scikit-learn), MLP (PyTorch), MLP (TensorFlow, optional) |
| Segmentation | KMeans, DBSCAN, Hierarchical (Agglomerative) |
| Anomaly detection | Isolation Forest, One-Class SVM, Local Outlier Factor, GMM (density threshold), Autoencoder (PyTorch) |
| Dimension reduction | PCA, t-SNE |

## Installation

```bash
git clone https://github.com/<your-username>/ml-pipeline-cli.git
cd ml-pipeline-cli
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

TensorFlow is **optional**. Install it only if you want the `mlp_tensorflow` model:

```bash
python -m pip install tensorflow
```

## Quickstart

```bash
# Compare all classifiers on Iris, with KNN hyperparameter search
python main.py --task classification --data_path data/iris.csv --target_col Species --model_name all --tune

# Cluster Iris without using the labels, estimating K automatically
python main.py --task segmentation --data_path data/iris_data.csv --model_name all --estimate_k

# Detect anomalies with all five detectors (opens a plot window)
python main.py --task anomaly_detection --data_path data/iris_data.csv --model_name all
```

## Usage

```text
python main.py --task <task> --data_path <file> [options]
```

| Option | Description | Default |
|---|---|---|
| `--task` | `classification`, `regression`, `segmentation`, `anomaly_detection`, `dimension_reduction` | required |
| `--data_path` | Input file (CSV, Excel or Parquet) | required |
| `--target_col` | Target column (supervised tasks only) | `None` |
| `--model_name` | One model, or `all` to compare every eligible one | `all` |
| `--scaler` | `standard`, `minmax` or `robust` | `standard` |
| `--tune` | Grid search for KNN | off |
| `--estimate_k` | Estimate K for KMeans with the silhouette score (K from 2 to 10) | off |
| `--n_components` | Number of dimensions for PCA / t-SNE | `2` |
| `--epochs` | Epochs (PyTorch / TensorFlow) or iterations (sklearn MLP) | `50` |
| `--learning_rate` | Learning rate for neural models | `0.001` |
| `--predict_sample` | Comma-separated values of one observation, in source column order | `None` |

### Separate features from target

```bash
python preprocess.py data/iris.csv --data_out iris_data.csv --label_out iris_label.csv
python preprocess.py data/telco-customer-churn.xls --target_col Churn --data_out telco_data.csv --label_out telco_label.csv
```

Output files are written to `data/`. Identifier columns are removed automatically.

### Predict a single observation

```bash
# Iris: the first value (17) is the ID and is ignored by the model
python main.py --task classification --data_path data/iris.csv --target_col Species \
  --model_name knn --predict_sample "17,5.4,3.9,1.3,0.4"
```

Values must follow the column order of the source file. If the same row exists in the training data, it is removed before training to avoid trivial predictions.

## Datasets

| Dataset | Use | Source |
|---|---|---|
| Iris | classification, clustering, anomalies | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/53/iris) |
| Telco Customer Churn | churn classification | IBM sample dataset |

> **Note:** `telco-customer-churn.xls` is a CSV file with an `.xls` extension. The loader detects the real format automatically.

## Results

<!-- Replace with your real numbers after running the commands. -->

### Iris, classification

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| KNN (tuned) | | | | |
| SVM | | | | |
| Random Forest | | | | |
| XGBoost | | | | |
| MLP (PyTorch) | | | | |

### Telco Churn, classification

| Model | Accuracy | F1 | Recall (Yes) |
|---|---|---|---|
| Random Forest | | | |
| XGBoost | | | |
| MLP (PyTorch) | | | |

On churn data, **Recall (Yes)** matters more than accuracy: it measures how many customers who actually leave are caught. A model can reach high accuracy while missing most churners, because the "No" class is much larger.

## Project structure

```text
ml-pipeline-cli/
├── main.py                  # CLI entry point
├── preprocess.py            # Split features / target, drop identifiers
├── models/
│   ├── estimators.py        # KNN tuning, optimal K estimation
│   ├── neural.py            # PyTorch MLP, autoencoder, TensorFlow MLP
│   └── task_executors.py    # One executor per task
├── utils/
│   ├── data.py              # Loading, cleaning, preprocessing pipeline
│   └── display.py           # Tables and plots (rich, matplotlib)
├── data/                    # Datasets
├── requirements.txt
└── README.md
```

## Design notes

- **No data leakage**: in supervised tasks the preprocessing pipeline is fitted on the training split, then applied to the test split and to new samples.
- **Fixed split**: 80/20 train/test, `random_state=42`, stratified for classification.
- **Unsupervised tasks never see the target**: segmentation and anomaly detection run on features only. An anomaly does not mean a customer will churn.
- **Fixed parameters** (current version): anomaly contamination is 10%, DBSCAN uses `eps=0.5` and `min_samples=5`, and KMeans defaults to `k=3` without `--estimate_k`.

## Limitations and roadmap

- [ ] Cross-validation instead of a single train/test split
- [ ] Hyperparameter search for all models, not only KNN
- [ ] Class-imbalance handling for churn (class weights, threshold tuning)
- [ ] Expose clustering and anomaly parameters as CLI options
- [ ] Seed PyTorch for fully reproducible runs
- [ ] Save and reload trained models (`joblib`)
- [ ] Unit tests (`pytest`) and CI with GitHub Actions
- [ ] Plots for dimensionality reduction
- [ ] Bundle a regression demo dataset

## Contributing

Issues and pull requests are welcome. Please open an issue first to discuss major changes.

## License

Distributed under the MIT License. See `LICENSE` for details.

## Author

**ENARS LUKUTU**, [GitHub](https://github.com/Enars-Lukutu) · [LinkedIn](https://linkedin.com/in/enars-lukutu)
