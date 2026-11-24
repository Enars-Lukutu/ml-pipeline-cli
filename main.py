import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import argparse
import sys

from utils.data import build_preprocessor, load_dataset, parse_new_sample
from utils.display import console, print_banner
from models.task_executors import (
    execute_classification_regression,
    execute_segmentation,
    execute_anomaly_detection,
    execute_dimension_reduction,
)

def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return number


def positive_float(value):
    number = float(value)
    if number <= 0:
        raise argparse.ArgumentTypeError('must be a positive number')
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Unified ML Pipeline CLI Tool")

    parser.add_argument(
        '--task', type=str, required=True,
        choices=['classification', 'regression', 'anomaly_detection', 'segmentation', 'dimension_reduction'],
        help="ML Task to execute."
    )
    parser.add_argument('--data_path', type=str, required=True, help="Path to input CSV or Parquet file.")
    parser.add_argument('--target_col', type=str, default=None, help="Name of target column for supervised tasks.")
    parser.add_argument(
        '--model_name', type=str, default='all',
        choices=[
            'all', 'kmeans', 'dbscan', 'hierarchical', 'knn', 'svm',
            'mlp_sklearn', 'mlp_pytorch', 'mlp_tensorflow', 'decision_tree', 'random_forest',
            'xgboost', 'isolation_forest', 'one_class_svm', 'lof', 'gmm',
            'autoencoder', 'pca', 'tsne'
        ],
        help="Select specific model or 'all' to compare all eligible algorithms."
    )
    parser.add_argument('--scaler', type=str, default='standard', choices=['standard', 'minmax', 'robust'])
    parser.add_argument('--estimate_k', action='store_true', help="Automate optimal K estimation for KMeans.")
    parser.add_argument('--tune', action='store_true', help="Automate hyperparameter search (e.g., Grid Search for KNN).")
    parser.add_argument('--n_components', type=int, default=2, help="Number of dimensions for reduction techniques.")
    parser.add_argument('--epochs', type=positive_int, default=50, help="Training epochs/iterations for neural models.")
    parser.add_argument('--learning_rate', type=positive_float, default=0.001, help="Learning rate for neural models.")
    parser.add_argument(
        '--predict_sample', type=str, default=None,
        help="Comma-separated feature values for classification; provide columns in source order."
    )

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    print_banner("Starting Machine Learning Pipeline")

    X_df, y, label_encoder, info = load_dataset(args.data_path, args.target_col)

    if args.task in ['classification', 'regression']:
        if y is None:
            console.print("[bold red]Error:[/bold red] Target column required for classification/regression.")
            sys.exit(1)
        if args.predict_sample and args.task != 'classification':
            console.print("[bold red]Error:[/bold red] --predict_sample is only valid for classification.")
            sys.exit(1)
        sample = parse_new_sample(args.predict_sample, info) if args.predict_sample else None
        execute_classification_regression(X_df, y, args, sample, label_encoder)
    elif args.task == 'segmentation':
        X = build_preprocessor(X_df, args.scaler).fit_transform(X_df)
        execute_segmentation(X, args)
    elif args.task == 'anomaly_detection':
        X = build_preprocessor(X_df, args.scaler).fit_transform(X_df)
        execute_anomaly_detection(X, args, X_df)
    elif args.task == 'dimension_reduction':
        X = build_preprocessor(X_df, args.scaler).fit_transform(X_df)
        execute_dimension_reduction(X, args)


if __name__ == '__main__':
    main()