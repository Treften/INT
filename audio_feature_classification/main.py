import sys
import pickle
from pathlib import Path
import random
import numpy as np
from tqdm import tqdm
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC, SVR
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.multioutput import MultiOutputRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import classification_report, mean_absolute_error
from sklearn.neural_network import MLPClassifier, MLPRegressor

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.compose import TransformedTargetRegressor
sys.path.append("../")
from accuracy import Accuracy, AccuracyRegression
from voice_feature_extraction import OpenSMILE
from pytorch.common.datasets_parsers.av_parser import AVDBParser


def get_data(dataset_root, file_list, max_num_clips=0):
    parser = AVDBParser(dataset_root, file_list, max_num_clips=max_num_clips)
    data = parser.get_data()
    print("clips:", len(data), "frames:", parser.get_dataset_size())
    return data

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

    import torch
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def calc_features(data, opensmile_root_dir, opensmile_config_path, task_type="classification"):
    vfe, features, targets, valid_clips = OpenSMILE(opensmile_root_dir, opensmile_config_path), [], [], []
    for clip in tqdm(data, desc="Calculating features", unit="files"):
        try:
            feat = np.asarray(vfe.process(clip.wav_rel_path), dtype=np.float32).reshape(-1)
            feat[~np.isfinite(feat)] = np.nan
            target = clip.labels if task_type == "classification" else [clip.valence, clip.arousal]
            features.append(feat)
            targets.append(target)
            valid_clips.append(clip)
        except Exception as e:
            print(f"Error processing {clip.wav_rel_path}: {e}")
    print("Processed clips:", len(features))
    return np.asarray(features, dtype=np.float32), np.asarray(targets, dtype=np.float32), valid_clips

def make_classification_metrics_table(results_per_seed, classifier):
    metric_labels = {
        "accuracy": "Accuracy",
        "macro_precision": "Macro Precision",
        "macro_recall": "Macro Recall",
        "macro_f1": "Macro F1",
        "weighted_precision": "Weighted Precision",
        "weighted_recall": "Weighted Recall",
        "weighted_f1": "Weighted F1",
    }

    seeds = list(results_per_seed.keys())
    rows = []

    for metric, label in metric_labels.items():
        values = [
            results_per_seed[seed][metric]
            for seed in seeds
        ]

        row = {
            "Model": classifier,
            "Metric": label,
        }

        for seed in seeds:
            row[f"Seed {seed}"] = results_per_seed[seed][metric]

        row["Mean"] = np.mean(values)
        row["Std"] = np.std(values, ddof=1) if len(values) > 1 else 0.0

        rows.append(row)

    return pd.DataFrame(rows)

def classification(
    X_train,
    X_test,
    y_train,
    y_test,
    accuracy_fn,
    pca_dim=0,
    classifier="svm",
    seeds=(42, 123, 2),
):
    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)

    y_train = np.asarray(y_train).reshape(-1).astype(int)
    y_test = np.asarray(y_test).reshape(-1).astype(int)

    if accuracy_fn is None:
        raise ValueError("accuracy_fn не должен быть None")

    if len(accuracy_fn.target_clips) != len(y_test):
        raise ValueError(
            "Количество целевых меток в Accuracy не совпадает с y_test"
        )

    X_train[~np.isfinite(X_train)] = np.nan
    X_test[~np.isfinite(X_test)] = np.nan

    results_per_seed = {}
    models_per_seed = {}
    predictions_per_seed = {}

    for seed in seeds:
        print("\n" + "=" * 25 + f" Seed: {seed} " + "=" * 25)

        # Создаём классификатор с текущим seed
        if classifier == "svm":
            estimator = SVC(
                kernel="rbf",
                C=3,
                class_weight="balanced",
                random_state=seed,
            )

        elif classifier == "extra_trees":
            estimator = ExtraTreesClassifier(
                n_estimators=500,
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
            )

        elif classifier == "random_forest":
            estimator = RandomForestClassifier(
                n_estimators=500,
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
            )

        elif classifier == "Logistic Regression":
            estimator = LogisticRegression(
                C=1.0,
                max_iter=3000,
                class_weight="balanced",
                random_state=seed,
            )

        elif classifier == "KNN":
            estimator = KNeighborsClassifier(
                n_neighbors=15,
                weights="distance",
            )

        elif classifier == "MLP":
            estimator = MLPClassifier(
                hidden_layer_sizes=(128, 64),
                activation="relu",
                solver="adam",
                alpha=1e-4,
                batch_size=256,
                learning_rate_init=1e-3,
                max_iter=400,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=20,
                random_state=seed,
            )

        else:
            raise ValueError(f"Unknown classifier: {classifier}")

        # Формируем pipeline
        steps = [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]

        if pca_dim > 0:
            components = min(
                pca_dim,
                X_train.shape[0] - 1,
                X_train.shape[1],
            )

            steps.append((
                "pca",
                PCA(
                    n_components=components,
                    random_state=seed,
                ),
            ))

        model = Pipeline(
            steps + [("classifier", estimator)]
        )

        model.fit(X_train, y_train)
        pred = model.predict(X_test)

        # Получаем метрики непосредственно по видео
        frame_metrics = accuracy_fn.calculate_metrics(
            y_test,
            pred,
        )

        print(f"\n=== {classifier}, seed={seed} ===")

        print(classification_report(
            y_test,
            pred,
            labels=accuracy_fn.labels,
            target_names=accuracy_fn.target_names,
            zero_division=0,
        ))

        for metric, value in frame_metrics.items():
            print(f"{metric}: {value:.4f}")

        results_per_seed[seed] = frame_metrics
        models_per_seed[seed] = model
        predictions_per_seed[seed] = pred

    # Формируем итоговую таблицу
    table = make_classification_metrics_table(
        results_per_seed,
        classifier,
    )

    print("\n" + "=" * 90)
    print(f"ИТОГОВЫЕ РЕЗУЛЬТАТЫ: {classifier}")
    print("=" * 90)

    print(table.round(4).to_string(index=False))

    # Сохраняем таблицу
    filename = (
        classifier.lower()
        .replace(" ", "_")
        + "_classification_metrics.csv"
    )

    table.to_csv(filename, index=False)

    # Выбираем модель с наибольшим Macro-F1
    best_seed = max(
        seeds,
        key=lambda s: results_per_seed[s]["macro_f1"],
    )

    best_model = models_per_seed[best_seed]
    best_pred = predictions_per_seed[best_seed]

    print(f"\nЛучшая модель: seed={best_seed}")
    print(
        f"Macro-F1: "
        f"{results_per_seed[best_seed]['macro_f1']:.4f}"
    )

    return best_model, best_pred
def make_regression_accuracy_table(
    results_per_seed,
    model_type,
    threshold,
):
    seeds = list(results_per_seed.keys())

    metric_labels = {
        "accuracy": f"Accuracy@{threshold}",
        "error_mean": "Excess Error Mean",
        "error_std": "Excess Error Std",
    }

    emotions = ["Valence", "Arousal"]

    rows = []

    for emotion in emotions:
        for metric, label in metric_labels.items():

            values = [
                results_per_seed[seed][emotion][metric]
                for seed in seeds
            ]

            row = {
                "Model": model_type,
                "Emotion": emotion,
                "Metric": label,
            }

            for seed in seeds:
                row[f"Seed {seed}"] = (
                    results_per_seed[seed][emotion][metric]
                )

            row["Mean"] = np.mean(values)
            row["Std"] = (
                np.std(values, ddof=1)
                if len(values) > 1 else 0.0
            )

            rows.append(row)

    return pd.DataFrame(rows)

def regression(
    X_train,
    X_test,
    y_train,
    y_test,
    accuracy_fn,
    model_type="extra_trees",
    seeds=(42, 123, 2),
):
    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)

    y_train = np.asarray(
        y_train,
        dtype=np.float32,
    ).reshape(-1, 2)

    y_test = np.asarray(
        y_test,
        dtype=np.float32,
    ).reshape(-1, 2)

    if accuracy_fn is None:
        raise ValueError("accuracy_fn не должен быть None")

    X_train[~np.isfinite(X_train)] = np.nan
    X_test[~np.isfinite(X_test)] = np.nan

    results_per_seed = {}
    models_per_seed = {}
    predictions_per_seed = {}

    emotions = ["Valence", "Arousal"]

    for seed in seeds:
        print("\n" + "=" * 25 + f" Seed: {seed} " + "=" * 25)

        # Создаём регрессор с текущим seed
        if model_type == "extra_trees":
            estimator = ExtraTreesRegressor(
                n_estimators=500,
                min_samples_leaf=2,
                random_state=seed,
                n_jobs=-1,
            )

        elif model_type == "Random Forest":
            estimator = make_pipeline(
                StandardScaler(),
                RandomForestRegressor(
                    n_estimators=500,
                    min_samples_leaf=2,
                    random_state=seed,
                    n_jobs=-1,
                ),
            )

        elif model_type == "svr":
            estimator = make_pipeline(
                StandardScaler(),
                MultiOutputRegressor(
                    SVR(
                        kernel="rbf",
                        C=3,
                        epsilon=0.1,
                    )
                ),
            )

        elif model_type == "Ridge":
            estimator = make_pipeline(
                StandardScaler(),
                Ridge(alpha=1.0),
            )

        elif model_type == "KNN":
            estimator = make_pipeline(
                StandardScaler(),
                KNeighborsRegressor(
                    n_neighbors=5,
                    weights="distance",
                ),
            )

        elif model_type == "MLP":
            estimator = TransformedTargetRegressor(
                regressor=make_pipeline(
                    StandardScaler(),
                    MLPRegressor(
                        hidden_layer_sizes=(256, 128),
                        activation="relu",
                        solver="adam",
                        alpha=1e-2,
                        batch_size=32,
                        learning_rate_init=3e-4,
                        max_iter=1000,
                        early_stopping=True,
                        validation_fraction=0.2,
                        n_iter_no_change=40,
                        random_state=seed,
                    ),
                ),
                transformer=StandardScaler(),
            )

        else:
            raise ValueError(f"Unknown regressor: {model_type}")

        # Общий pipeline с обработкой пропусков
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            estimator,
        )

        model.fit(X_train, y_train)
        pred = model.predict(X_test)

        print(f"\n=== {model_type}, seed={seed} ===")

        for i, emotion in enumerate(emotions):
            mae = mean_absolute_error(
                y_test[:, i],
                pred[:, i],
            )

            rmse = np.sqrt(
                mean_squared_error(
                    y_test[:, i],
                    pred[:, i],
                )
            )

            r2 = r2_score(
                y_test[:, i],
                pred[:, i],
            )

            print(
                f"{emotion}: "
                f"MAE={mae:.4f}, "
                f"RMSE={rmse:.4f}, "
                f"R2={r2:.4f}"
            )

        # Метрики AccuracyRegression
        accuracy_metrics = accuracy_fn.by_clips(
            y_test,
            pred,
        )

        results_per_seed[seed] = accuracy_metrics
        models_per_seed[seed] = model
        predictions_per_seed[seed] = pred

    # Итоговая таблица AccuracyRegression
    table = make_regression_accuracy_table(
        results_per_seed,
        model_type,
        accuracy_fn.threshold,
    )

    print("\n" + "=" * 90)
    print(f"ИТОГОВЫЕ РЕЗУЛЬТАТЫ РЕГРЕССИИ: {model_type}")
    print("=" * 90)

    print(table.round(4).to_string(index=False))

    filename = (
        model_type.lower()
        .replace(" ", "_")
        + "_regression_accuracy_metrics.csv"
    )

    table.to_csv(filename, index=False)

    # Возвращаем модель с наибольшей Accuracy в среднем
    mean_accuracy = {
        seed: np.mean([
            results_per_seed[seed][emotion]["accuracy"]
            for emotion in emotions
        ])
        for seed in seeds
    }

    best_seed = max(
        seeds,
        key=lambda s: mean_accuracy[s],
    )

    best_model = models_per_seed[best_seed]
    best_pred = predictions_per_seed[best_seed]

    print(f"\nЛучшая модель: seed={best_seed}")
    print(f"Средняя Accuracy: {mean_accuracy[best_seed]:.3f}%")

    return best_model, best_pred


if __name__ == "__main__":
    experiment_name, max_num_clips, use_dump = "exp_1", 0, False
    task_type = "classification"  # "classification", "regression"
    set_seed(42)
    opensmile_root_dir = Path("/content/opensmile-2.3.0")
    opensmile_config_path = opensmile_root_dir / "config/gemaps/eGeMAPSv01a.conf"

    base_dir = Path("/content/INT/data/OMGEmotionChallenge")
    train_root, test_root = base_dir / "omg_TrainVideos/frames", base_dir / "omg_ValidVideos/frames"
    train_list, test_list = base_dir / "omg_TrainVideos/train_data_with_landmarks.txt", base_dir / "omg_ValidVideos/valid_data_with_landmarks.txt"

    dump_path = Path(f"{experiment_name}_{task_type}.pickle")
    if not use_dump:
        train_feat, train_y, train_data = calc_features(get_data(train_root, train_list, max_num_clips), opensmile_root_dir, opensmile_config_path, task_type)
        test_feat, test_y, test_data = calc_features(get_data(test_root, test_list, max_num_clips), opensmile_root_dir, opensmile_config_path, task_type)
        accuracy_fn = Accuracy(test_data, experiment_name) if task_type == "classification" else AccuracyRegression(test_data)
        with open(dump_path, "wb") as f:
            pickle.dump([train_feat, train_y, test_feat, test_y, accuracy_fn], f)
    else:
        with open(dump_path, "rb") as f:
            train_feat, train_y, test_feat, test_y, accuracy_fn = pickle.load(f)

    if task_type == "classification":
        # classification(train_feat, test_feat, train_y, test_y, accuracy_fn, classifier="svm")
        # classification(train_feat, test_feat, train_y, test_y, accuracy_fn, classifier="extra_trees")
        # classification(train_feat, test_feat, train_y, test_y, accuracy_fn, classifier="random_forest")
        # classification(train_feat, test_feat, train_y, test_y, accuracy_fn, classifier="Logistic Regression")
        classification(train_feat, test_feat, train_y, test_y, accuracy_fn, classifier="MLP")
    else:
        regression(train_feat, test_feat, train_y, test_y, accuracy_fn, model_type="extra_trees")
        regression(train_feat, test_feat, train_y, test_y, accuracy_fn, model_type="svr")
        regression(train_feat, test_feat, train_y, test_y, accuracy_fn, model_type="Random Forest")
        regression(train_feat, test_feat, train_y, test_y, accuracy_fn, model_type="Ridge")
        regression(train_feat, test_feat, train_y, test_y, accuracy_fn, model_type="MLP")