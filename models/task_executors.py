import argparse
import importlib.util
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_squared_error, mean_absolute_error, r2_score,
    silhouette_score, calinski_harabasz_score, davies_bouldin_score,
    confusion_matrix
)
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from xgboost import XGBClassifier, XGBRegressor

# Local modules
from models.estimators import estimate_best_k_kmeans, tune_knn
from models.neural import train_pytorch_mlp, get_autoencoder_reconstruction_error, train_tensorflow_mlp
from utils.data import build_preprocessor
from utils.display import console, plot_anomalies, print_anomalies, print_results_table


def _classification_metrics(y_true, predictions, label_encoder=None):
    metrics = {
        "Accuracy": f"{accuracy_score(y_true, predictions):.4f}",
        "Precision": f"{precision_score(y_true, predictions, average='weighted', zero_division=0):.4f}",
        "Recall": f"{recall_score(y_true, predictions, average='weighted', zero_division=0):.4f}",
        "F1-Score": f"{f1_score(y_true, predictions, average='weighted', zero_division=0):.4f}"
    }
    if label_encoder is not None and {'No', 'Yes'}.issubset(label_encoder.classes_):
        positive_label = int(np.flatnonzero(label_encoder.classes_ == 'Yes')[0])
        metrics["Recall Yes"] = (
            f"{recall_score(y_true, predictions, labels=[positive_label], average=None, zero_division=0)[0]:.4f}"
        )
    return metrics


def _print_churn_confusion(y_true, predictions, label_encoder, model_name):
    if label_encoder is not None and {'No', 'Yes'}.issubset(label_encoder.classes_):
        labels = [
            int(np.flatnonzero(label_encoder.classes_ == value)[0])
            for value in ('No', 'Yes')
        ]
        matrix = confusion_matrix(y_true, predictions, labels=labels)
        console.print(
            f"{model_name} confusion (rows/columns No, Yes): {matrix.tolist()}",
            markup=False
        )


def execute_classification_regression(
        X_df, y: np.ndarray, args: argparse.Namespace, sample=None, label_encoder=None):
    is_regression = (args.task == 'regression')

    if sample is not None:
        matching_rows = X_df.eq(sample.iloc[0]).all(axis=1).to_numpy()
        if matching_rows.any():
            X_df = X_df.loc[~matching_rows].reset_index(drop=True)
            y = y[~matching_rows]
            console.print(
                f"[yellow]Échantillon identique retiré de l'apprentissage : "
                f"{int(matching_rows.sum())} ligne(s).[/yellow]"
            )

    train_idx, test_idx = train_test_split(
        np.arange(len(X_df)),
        test_size=0.2,
        random_state=42,
        stratify=None if is_regression else y
    )
    X_train_df, X_test_df = X_df.iloc[train_idx], X_df.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    preprocessor = build_preprocessor(X_train_df, args.scaler)
    X_train = preprocessor.fit_transform(X_train_df)
    X_test = preprocessor.transform(X_test_df)
    X_sample = preprocessor.transform(sample) if sample is not None else None

    models = {}
    if args.model_name and args.model_name != 'all':
        target_models = [args.model_name]
    else:
        target_models = [
            'knn', 'svm', 'mlp_sklearn', 'mlp_pytorch', 'decision_tree', 'random_forest', 'xgboost'
        ]
        if importlib.util.find_spec('tensorflow') is not None:
            target_models.append('mlp_tensorflow')
        else:
            console.print("[yellow]TensorFlow absent : MLP TensorFlow ignoré dans la comparaison.[/yellow]")
    if 'mlp_tensorflow' in target_models and importlib.util.find_spec('tensorflow') is None:
        raise RuntimeError("Le modèle mlp_tensorflow a été demandé, mais TensorFlow n'est pas installé.")

    for m in target_models:
        if m == 'knn':
            params = tune_knn(X_train, y_train, is_regression) if args.tune else {}
            models['KNN'] = KNeighborsRegressor(**params) if is_regression else KNeighborsClassifier(**params)
        elif m == 'svm':
            models['SVM'] = SVR() if is_regression else SVC(probability=True)
        elif m == 'mlp_sklearn':
            models['MLP (sklearn)'] = (
                MLPRegressor(random_state=42, max_iter=args.epochs, learning_rate_init=args.learning_rate)
                if is_regression else
                MLPClassifier(random_state=42, max_iter=args.epochs, learning_rate_init=args.learning_rate)
            )
        elif m == 'decision_tree':
            models['Decision Tree'] = DecisionTreeRegressor(
                random_state=42) if is_regression else DecisionTreeClassifier(random_state=42)
        elif m == 'random_forest':
            models['Random Forest'] = RandomForestRegressor(
                random_state=42) if is_regression else RandomForestClassifier(random_state=42)
        elif m == 'xgboost':
            models['XGBoost'] = XGBRegressor(random_state=42) if is_regression else XGBClassifier(random_state=42,
                                                                                                  eval_metric='logloss')

    results = []
    sample_predictions = []

    # Run Standard scikit-learn & XGBoost Models
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        if is_regression:
            result = {
                "Model": name,
                "MSE": f"{mean_squared_error(y_test, preds):.4f}",
                "MAE": f"{mean_absolute_error(y_test, preds):.4f}",
                "R2": f"{r2_score(y_test, preds):.4f}"
            }
        else:
            result = {"Model": name, **_classification_metrics(y_test, preds, label_encoder)}
            _print_churn_confusion(y_test, preds, label_encoder, name)
        if X_sample is not None and not is_regression:
            sample_pred = model.predict(X_sample)[0]
            sample_predictions.append({
                "Model": name,
                "Prediction": (
                    label_encoder.inverse_transform([int(sample_pred)])[0]
                    if label_encoder is not None else str(sample_pred)
                )
            })
        results.append(result)

    if 'mlp_pytorch' in target_models:
        pt_model = train_pytorch_mlp(
            X_train, y_train, is_regression=is_regression,
            epochs=args.epochs, lr=args.learning_rate
        )
        pt_model.eval()
        with torch.no_grad():
            t_preds = pt_model(torch.tensor(X_test, dtype=torch.float32))
            if is_regression:
                preds = t_preds.numpy().squeeze()
                result = {
                    "Model": "MLP (PyTorch)",
                    "MSE": f"{mean_squared_error(y_test, preds):.4f}",
                    "MAE": f"{mean_absolute_error(y_test, preds):.4f}",
                    "R2": f"{r2_score(y_test, preds):.4f}"
                }
            else:
                preds = torch.argmax(t_preds, dim=1).numpy()
                result = {"Model": "MLP (PyTorch)", **_classification_metrics(y_test, preds, label_encoder)}
                _print_churn_confusion(y_test, preds, label_encoder, "MLP (PyTorch)")
            if X_sample is not None:
                sample_tensor = torch.tensor(X_sample, dtype=torch.float32)
                sample_pred = torch.argmax(pt_model(sample_tensor), dim=1).item()
                sample_predictions.append({
                    "Model": "MLP (PyTorch)",
                    "Prediction": (
                        label_encoder.inverse_transform([sample_pred])[0]
                        if label_encoder is not None else str(sample_pred)
                    )
                })
            results.append(result)

    if 'mlp_tensorflow' in target_models:
        tf_model = train_tensorflow_mlp(
            X_train, y_train, is_regression=is_regression,
            epochs=args.epochs, lr=args.learning_rate
        )
        tf_preds = tf_model.predict(X_test, verbose=0)

        if is_regression:
            preds = tf_preds.squeeze()
            result = {
                "Model": "MLP (TensorFlow)",
                "MSE": f"{mean_squared_error(y_test, preds):.4f}",
                "MAE": f"{mean_absolute_error(y_test, preds):.4f}",
                "R2": f"{r2_score(y_test, preds):.4f}"
            }
        else:
            num_classes = len(np.unique(y_train))
            if num_classes == 2:
                preds = (tf_preds > 0.5).astype(int).squeeze()
            else:
                preds = np.argmax(tf_preds, axis=1)

            result = {"Model": "MLP (TensorFlow)", **_classification_metrics(y_test, preds, label_encoder)}
            _print_churn_confusion(y_test, preds, label_encoder, "MLP (TensorFlow)")
        if X_sample is not None:
            sample_preds = tf_model.predict(X_sample, verbose=0)
            if is_regression:
                sample_pred = sample_preds.squeeze()[0]
            elif len(np.unique(y_train)) == 2:
                sample_pred = int(sample_preds[0, 0] > 0.5)
            else:
                sample_pred = int(np.argmax(sample_preds, axis=1)[0])
            sample_predictions.append({
                "Model": "MLP (TensorFlow)",
                "Prediction": (
                    label_encoder.inverse_transform([int(sample_pred)])[0]
                    if label_encoder is not None else str(sample_pred)
                )
            })
        results.append(result)

    print_results_table(f"Results Comparison: {args.task.capitalize()}", results, style_color="cyan")
    if sample_predictions:
        print_results_table("Sample Predictions", sample_predictions, style_color="cyan")


def execute_segmentation(X: np.ndarray, args: argparse.Namespace):
    target_models = [args.model_name] if args.model_name and args.model_name != 'all' else ['kmeans', 'dbscan',
                                                                                            'hierarchical']
    results = []

    for m in target_models:
        if m == 'kmeans':
            k = estimate_best_k_kmeans(X) if args.estimate_k else 3
            model = KMeans(n_clusters=k, random_state=42)
            labels = model.fit_predict(X)
            name = f"KMeans (k={k})"
        elif m == 'dbscan':
            model = DBSCAN(eps=0.5, min_samples=5)
            labels = model.fit_predict(X)
            name = "DBSCAN"
        elif m == 'hierarchical':
            model = AgglomerativeClustering(n_clusters=3)
            labels = model.fit_predict(X)
            name = "Hierarchical"

        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        if n_clusters > 1:
            results.append({
                "Model": name,
                "Clusters": str(n_clusters),
                "Silhouette": f"{silhouette_score(X, labels):.4f}",
                "Calinski-Harabasz": f"{calinski_harabasz_score(X, labels):.2f}",
                "Davies-Bouldin": f"{davies_bouldin_score(X, labels):.4f}"
            })
        else:
            results.append({
                "Model": name,
                "Clusters": str(n_clusters),
                "Silhouette": "N/A",
                "Calinski-Harabasz": "N/A",
                "Davies-Bouldin": "N/A"
            })

    print_results_table("Segmentation Results", results, style_color="green")


def execute_anomaly_detection(X: np.ndarray, args: argparse.Namespace, X_df):
    target_models = [args.model_name] if args.model_name and args.model_name != 'all' else [
        'isolation_forest', 'one_class_svm', 'lof', 'gmm', 'autoencoder'
    ]
    n_components = min(2, X.shape[0], X.shape[1])
    projection = PCA(n_components=n_components).fit_transform(X)
    if n_components == 1:
        projection = np.column_stack((projection[:, 0], np.zeros(len(X))))
    results = []
    model_detections = []

    for m in target_models:
        if m == 'isolation_forest':
            model = IsolationForest(contamination=0.1, random_state=42)
            preds = model.fit_predict(X)
            anomalies = np.sum(preds == -1)
            name = "Isolation Forest"
        elif m == 'one_class_svm':
            model = OneClassSVM(nu=0.1)
            preds = model.fit_predict(X)
            anomalies = np.sum(preds == -1)
            name = "OneClassSVM"
        elif m == 'lof':
            model = LocalOutlierFactor(n_neighbors=20, contamination=0.1)
            preds = model.fit_predict(X)
            anomalies = np.sum(preds == -1)
            name = "Local Outlier Factor"
        elif m == 'gmm':
            gmm = GaussianMixture(n_components=2, random_state=42).fit(X)
            scores = gmm.score_samples(X)
            threshold = np.percentile(scores, 10)
            mask = scores < threshold
            anomalies = np.sum(mask)
            name = "GMM (Density Threshold)"
        elif m == 'autoencoder':
            errors = get_autoencoder_reconstruction_error(
                X, epochs=args.epochs, lr=args.learning_rate
            )
            threshold = np.percentile(errors, 90)
            mask = errors > threshold
            anomalies = np.sum(mask)
            name = "Autoencoder (PyTorch)"

        if m in ('isolation_forest', 'one_class_svm', 'lof'):
            mask = preds == -1
        print_anomalies(name, X_df, mask)
        model_detections.append((name, mask))
        results.append({
            "Model": name,
            "Total Instances": str(len(X)),
            "Anomalies Detected": str(anomalies)
        })

    print_results_table("Anomaly Detection Summary", results, style_color="magenta")
    plot_anomalies(projection, model_detections)


def execute_dimension_reduction(X: np.ndarray, args: argparse.Namespace):
    n_components = args.n_components
    target_models = [args.model_name] if args.model_name and args.model_name != 'all' else ['pca', 'tsne']

    results = []
    for m in target_models:
        if m == 'pca':
            pca = PCA(n_components=n_components)
            _ = pca.fit_transform(X)
            var_ratio = np.sum(pca.explained_variance_ratio_)
            results.append({
                "Method": "PCA",
                "Components": str(n_components),
                "Explained Variance Ratio": f"{var_ratio:.4f}"
            })
        elif m == 'tsne':
            tsne = TSNE(n_components=min(n_components, 3), random_state=42)
            _ = tsne.fit_transform(X)
            results.append({
                "Method": "t-SNE",
                "Components": str(min(n_components, 3)),
                "Explained Variance Ratio": "N/A"
            })

    print_results_table("Dimensionality Reduction Summary", results, style_color="yellow")