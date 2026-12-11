import sys

sys.path.append("../")

import os
import pickle
import random

from pathlib import Path
import matplotlib.pyplot as plt
from accuracy import Accuracy, AccuracyRegression
import cv2
import numpy as np
from tqdm import tqdm
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import median_absolute_error, explained_variance_score
from pytorch.common.datasets_parsers.av_parser import AVDBParser
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.decomposition import PCA
from sklearn.svm import SVC, SVR
from sklearn.ensemble import ExtraTreesRegressor, RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.multioutput import MultiOutputRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, classification_report
from collections import Counter


def count_clips_by_class(data, split_name="Dataset"):
    class_counts = Counter()
    class_names = {}
    clips_without_labels = 0
    fractional_labels = 0

    for clip in data:
        if clip.labels is None:
            clips_without_labels += 1
            continue

        # Используем готовую метку DataGroup (медиану по кадрам)
        label = float(clip.labels)

        # Сохраняем целочисленные метки как int
        if label.is_integer():
            label = int(label)
        else:
            fractional_labels += 1

        class_counts[label] += 1

        if clip.text_labels is not None:
            class_names[label] = str(clip.text_labels)

    total = sum(class_counts.values())

    print(f"\n{'=' * 50}")
    print(f"Распределение клипов по классам: {split_name}")
    print(f"{'=' * 50}")

    for label in sorted(class_counts):
        count = class_counts[label]
        percentage = count / total * 100 if total else 0

        name = class_names.get(label, "")
        class_name = f" ({name})" if name else ""

        print(
            f"Класс {label}{class_name}: "
            f"{count} клипов ({percentage:.2f}%)"
        )

    print("-" * 50)
    print(f"Всего клипов: {total}")
    print(f"Клипов без меток: {clips_without_labels}")
    print(f"Клипов с нецелочисленной медианой labels: {fractional_labels}")

    return dict(class_counts)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

    import torch
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_data(dataset_root, file_list, max_num_clips=0, max_num_samples=70):
    dataset_parser = AVDBParser(
        dataset_root,
        os.path.join(dataset_root, file_list),
        max_num_clips=max_num_clips,
        max_num_samples=max_num_samples,
        ungroup=False,
        load_image=True,
    )
    data = dataset_parser.get_data()
    print("clips count:", len(data))
    print("frames count:", dataset_parser.get_dataset_size())
    return data



def geometry_features(p):
    def d(i, j):
        return np.linalg.norm(p[i] - p[j])

    eps = 1e-6
    eye = d(36, 45) + eps
    mouth = d(48, 54) + eps
    face = d(0, 16) + eps

    return np.asarray([
        d(62, 66) / mouth,
        d(63, 65) / mouth,
        d(51, 57) / mouth,
        d(37, 41) / eye,
        d(38, 40) / eye,
        d(43, 47) / eye,
        d(44, 46) / eye,
        d(21, 22) / eye,
        d(19, 24) / eye,
        d(27, 30) / eye,
        mouth / face,
        d(31, 35) / face,
        abs(d(37, 41) - d(44, 46)) / eye,
        abs(d(38, 40) - d(43, 47)) / eye,
        abs(d(36, 39) - d(42, 45)) / eye,
        abs(d(48, 51) - d(51, 54)) / mouth,
    ], dtype=np.float32)


def calc_features(data):
    feat, targets = [], []
    clip_feat, clip_va_targets = [], []

    pairs_68 = [
        (36, 39), (42, 45), (37, 41), (38, 40),
        (43, 47), (44, 46), (21, 22), (19, 24),
        (27, 30), (31, 35), (48, 54), (51, 57),
        (62, 66), (63, 65), (48, 60), (54, 64),
        (17, 26), (36, 45), (39, 42),
    ]

    for clip in tqdm(data, desc="calc video features", unit="files"):
        rm_list = []
        clip_features = []
        prev_points = None

        for sample in clip.data_samples:
            try:
                points = np.asarray(sample.landmarks, dtype=np.float32)

                if (
                    points.ndim != 2
                    or points.shape[1] != 2
                    or len(points) < 68
                    or not np.isfinite(points).all()
                    or sample.labels is None
                ):
                    rm_list.append(sample)
                    continue

                left_eye = points[36:42].mean(axis=0)
                right_eye = points[42:48].mean(axis=0)
                center = (left_eye + right_eye) / 2
                scale = np.linalg.norm(right_eye - left_eye)

                if not np.isfinite(scale) or scale < 1e-6:
                    rm_list.append(sample)
                    continue

                p = (points[:68] - center) / scale

                distances = np.asarray(
                    [np.linalg.norm(p[a] - p[b]) for a, b in pairs_68],
                    dtype=np.float32,
                )

                hull = cv2.convexHull(p.astype(np.float32))
                area = cv2.contourArea(hull)
                perimeter = cv2.arcLength(hull, True)

                base = np.concatenate([
                    p.flatten(),
                    distances,
                    np.asarray([
                        area,
                        perimeter,
                        area / (perimeter ** 2 + 1e-8),
                    ], dtype=np.float32),
                     geometry_features(p),
                ])

                delta = (
                    np.zeros_like(p)
                    if prev_points is None
                    else p - prev_points
                )

                temporal = np.concatenate([
                    delta.flatten(),
                    np.abs(delta).mean(axis=0),
                ])
                #feature = temporal
                #feature = base
                feature = np.concatenate([base, temporal])

                if not np.isfinite(feature).all():
                    rm_list.append(sample)
                    continue

                feat.append(feature)
                targets.append(int(sample.labels))
                clip_features.append(feature)
                prev_points = p.copy()

            except (ValueError, TypeError, IndexError):
                rm_list.append(sample)

        if clip_features:
            clip_feat.append(np.mean(clip_features, axis=0))
            clip_va_targets.append([clip.valence, clip.arousal])

        for sample in rm_list:
            clip.data_samples.remove(sample)

    if not feat:
        raise ValueError("Не удалось извлечь ни одного признакового вектора.")

    print("feat count:", len(feat))
    print("feature dimension:", len(feat[0]))
    print("targets count:", len(targets))
    print("clip feature count:", len(clip_feat))

    return (
        np.asarray(feat, dtype=np.float32),
        np.asarray(targets, dtype=np.int64),
        np.asarray(clip_feat, dtype=np.float32),
        np.asarray(clip_va_targets, dtype=np.float32),
    )

def make_classification_table(results_per_seed, seeds, level):
    metric_names = [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1",
    ]

    metric_labels = {
        "accuracy": "Accuracy",
        "macro_precision": "Macro Precision",
        "macro_recall": "Macro Recall",
        "macro_f1": "Macro F1",
        "weighted_precision": "Weighted Precision",
        "weighted_recall": "Weighted Recall",
        "weighted_f1": "Weighted F1",
    }

    rows = []

    model_names = list(results_per_seed[seeds[0]].keys())

    for model_name in model_names:
        for metric in metric_names:

            values = []

            row = {
                "Model": model_name,
                "Metric": metric_labels[metric],
            }

            for i, seed in enumerate(seeds):
                metrics = results_per_seed[seed][model_name][level]

                if metrics is None:
                    continue

                value = metrics[metric]
                values.append(value)

                row[f"Seed {seed}"] = value

            if not values:
                continue

            row["Mean"] = np.mean(values)
            row["Std"] = np.std(values, ddof=1) if len(values) > 1 else 0.0

            rows.append(row)

    import pandas as pd

    return pd.DataFrame(rows)

def classification(
    X_train, X_test, y_train, y_test,
    accuracy_fn=None, pca_dim=0,
):
    seeds = [42, 123, 2]  
    results_per_seed = {}
    
    best_model = None
    best_pred = None

    for seed in seeds:
        print(f"\n{'='*20} Seed: {seed} {'='*20}")
        
        models = {
            # "SVM": make_pipeline(
            #     StandardScaler(),
            #     *([PCA(n_components=min(
            #         pca_dim, X_train.shape[1], X_train.shape[0] - 1
            #     ))] if pca_dim > 0 else []),
            #     SVC(C=3.0, kernel="rbf", class_weight="balanced", random_state=seed),
            # ),
            # "Logistic Regression": make_pipeline(
            #     StandardScaler(),
            #     LogisticRegression(
            #         C=1.0, max_iter=3000, class_weight="balanced", random_state=seed
            #     ),
            # ),
            # "Extra Trees": ExtraTreesClassifier(
            #     n_estimators=300,
            #     min_samples_leaf=2,
            #     max_features=0.8,
            #     class_weight="balanced",
            #     random_state=seed,
            #     n_jobs=-1,
            # ),
            # "Random Forest": RandomForestClassifier(
            #     n_estimators=300,
            #     min_samples_leaf=2,
            #     class_weight="balanced_subsample",
            #     random_state=seed,
            #     n_jobs=-1,
            # ),
            "MLP": make_pipeline(
            StandardScaler(),
            MLPClassifier(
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
            ),
        ),
        }

        results = {}
        for name, model in models.items():
            model.fit(X_train, y_train)
            pred = model.predict(X_test)

            if accuracy_fn is not None:
                frame_metrics = accuracy_fn.by_frames(pred)
                clip_metrics = accuracy_fn.by_clips(pred)
            else:
                frame_metrics = {
                    "accuracy": accuracy_score(y_test, pred),
                    "macro_precision": precision_score(
                        y_test, pred, average="macro", zero_division=0
                    ),
                    "macro_recall": recall_score(
                        y_test, pred, average="macro", zero_division=0
                    ),
                    "macro_f1": f1_score(
                        y_test, pred, average="macro", zero_division=0
                    ),
                    "weighted_precision": precision_score(
                        y_test, pred, average="weighted", zero_division=0
                    ),
                    "weighted_recall": recall_score(
                        y_test, pred, average="weighted", zero_division=0
                    ),
                    "weighted_f1": f1_score(
                        y_test, pred, average="weighted", zero_division=0
                    ),
                }
                clip_metrics = None

            results[name] = {
                "model": model,
                "pred": pred,
                "frame_metrics": frame_metrics,
                "clip_metrics": clip_metrics,

                "accuracy": frame_metrics["accuracy"],
                "precision": frame_metrics["macro_precision"],
                "recall": frame_metrics["macro_recall"],
                "macro_f1": frame_metrics["macro_f1"],
            }

            print(
                f"\n{name}: "
                f"accuracy={results[name]['accuracy']:.4f}, "
                f"precision={results[name]['precision']:.4f}, "
                f"recall={results[name]['recall']:.4f}, "
                f"macro-F1={results[name]['macro_f1']:.4f}"
            )

        print("\nСравнение моделей:")
        for name, result in sorted(
            results.items(),
            key=lambda item: item[1]["macro_f1"],
            reverse=True,
        ):
            print(
                f"{name:22s} "
                f"accuracy={result['accuracy']:.4f} "
                f"macro-F1={result['macro_f1']:.4f}"
            )

        name = "MLP"
        model = results[name]["model"]
        y_pred = results[name]["pred"]

        # print(f"\nClassification report: {name}")
        # print(classification_report(
        #     y_test, y_pred, zero_division=0
        # ))

        # if accuracy_fn is not None:
        #     accuracy_fn.by_frames(y_pred)
        #     accuracy_fn.by_clips(y_pred)

        results_per_seed[seed] = results
        best_model = model
        best_pred = y_pred


    frame_table = make_classification_table(
        results_per_seed,
        seeds,
        level="frame_metrics",
    )

    clip_table = make_classification_table(
        results_per_seed,
        seeds,
        level="clip_metrics",
    )

    print("\nСредние результаты классификации по кадрам:")
    print(frame_table.round(4).to_string(index=False))

    print("\nСредние результаты классификации по видео:")
    print(clip_table.round(4).to_string(index=False))

    frame_table.to_csv("classification_frames_metrics.csv", index=False)
    clip_table.to_csv("classification_clips_metrics.csv", index=False)
    return best_model, best_pred



def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    mean_true = np.mean(y_true)
    mean_pred = np.mean(y_pred)

    var_true = np.mean((y_true - mean_true) ** 2)
    var_pred = np.mean((y_pred - mean_pred) ** 2)

    covariance = np.mean(
        (y_true - mean_true) * (y_pred - mean_pred)
    )

    ccc = (
        2 * covariance /
        (var_true + var_pred + (mean_true - mean_pred) ** 2 + 1e-12)
    )

    pearson = (
        pearsonr(y_true, y_pred)[0]
        if np.std(y_true) > 1e-12 and np.std(y_pred) > 1e-12
        else 0.0
    )

    spearman = spearmanr(y_true, y_pred)[0]

    if not np.isfinite(spearman):
        spearman = 0.0

    bias = np.mean(y_pred - y_true)

    medae = median_absolute_error(y_true, y_pred)
    evs = explained_variance_score(y_true, y_pred)

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "CCC": ccc,
        "Pearson": pearson,
        "Spearman": spearman,
        "Bias": bias,
        "MedAE": medae,
        "EVS": evs,
    }
def plot_actual_vs_predicted(
    y_true,
    y_pred,
    seed,
    model_name,
    save_dir="regression_plots",
):
    emotions = ["Valence", "Arousal"]

    Path(save_dir).mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for i, emotion in enumerate(emotions):
        ax = axes[i]

        true = y_true[:, i]
        pred = y_pred[:, i]

        # Диапазон для диагонали идеального предсказания
        min_val = min(true.min(), pred.min())
        max_val = max(true.max(), pred.max())

        # Scatter plot
        ax.scatter(
            true,
            pred,
            alpha=0.6,
            s=25,
            edgecolors="none",
        )

        ax.plot(
            [min_val, max_val],
            [min_val, max_val],
            linestyle="--",
            label="Perfect prediction",
        )

        ax.set_xlabel("Actual values")
        ax.set_ylabel("Predicted values")
        ax.set_title(emotion)

        ax.set_xlim(min_val, max_val)
        ax.set_ylim(min_val, max_val)
        ax.set_aspect("equal", adjustable="box")

        ax.grid(alpha=0.3)
        ax.legend()

    fig.suptitle(
        f"Actual vs Predicted: {model_name} | Seed {seed}"
    )

    plt.tight_layout()

    filename = f"{model_name.lower().replace(' ', '_')}_seed_{seed}.png"

    plt.savefig(
        Path(save_dir) / filename,
        dpi=200,
        bbox_inches="tight",
    )

    plt.show()
    plt.close(fig)

def regression(
    X_train, X_test, y_train, y_test,
    accuracy_fn=None,
    seeds=(42, 123, 2),
):
    model_names = None

    metrics_history = {}
    metrics_history_avg = {}
    accuracy_history = {}

    results_per_seed = {}

    emotions = ["Valence", "Arousal"]
    metric_names = [
    "MAE",
    "RMSE",
    "R2",
    "CCC",
    "Pearson",
    "Spearman",
    "Bias",
    "MedAE",
    "EVS",
]
    print("Train targets:")
    for i, emotion in enumerate(emotions):
        print(
            emotion,
            "min:", y_train[:, i].min(),
            "max:", y_train[:, i].max(),
            "mean:", y_train[:, i].mean(),
            "std:", y_train[:, i].std(),
        )

    print("\nTest targets:")
    for i, emotion in enumerate(emotions):
        print(
            emotion,
            "min:", y_test[:, i].min(),
            "max:", y_test[:, i].max(),
            "mean:", y_test[:, i].mean(),
            "std:", y_test[:, i].std(),
        )

    for seed in seeds:
        print("\n" + "=" * 25 + f" Seed: {seed} " + "=" * 25)

        models = {
            # "Extra Trees": make_pipeline(
            #     StandardScaler(),
            #     ExtraTreesRegressor(
            #         n_estimators=400,
            #         min_samples_leaf=2,
            #         random_state=seed,
            #         n_jobs=-1,
            #     ),
            # ),

            # "Random Forest": make_pipeline(
            #     StandardScaler(),
            #     RandomForestRegressor(
            #         n_estimators=400,
            #         min_samples_leaf=2,
            #         random_state=seed,
            #         n_jobs=-1,
            #     ),
            # ),

            # "SVR": make_pipeline(
            #     StandardScaler(),
            #     MultiOutputRegressor(
            #         SVR(
            #             kernel="rbf",
            #             C=3,
            #             epsilon=0.1,
            #         )
            #     ),
            # ),

            # "Ridge": make_pipeline(
            #     StandardScaler(),
            #     Ridge(alpha=1.0),
            # ),

            # "KNN": make_pipeline(
            #     StandardScaler(),
            #     KNeighborsRegressor(
            #         n_neighbors=15,
            #         weights="distance",
            #     ),
            # ),

            "MLP": TransformedTargetRegressor(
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
            ),
            "Dummy": make_pipeline(
    StandardScaler(),
    MultiOutputRegressor(
        DummyRegressor(strategy="mean")
    ),
),
        }

        if model_names is None:
            model_names = list(models.keys())

            metrics_history = {
                name: {
                    emotion: {metric: [] for metric in metric_names}
                    for emotion in emotions
                }
                for name in model_names
            }

            metrics_history_avg = {
                name: {metric: [] for metric in metric_names}
                for name in model_names
            }

            accuracy_history = {
                name: {
                    emotion: []
                    for emotion in emotions
                }
                for name in model_names
            }
    
        results = {}

        for name, model in models.items():
            print(f"\nОбучение модели: {name}...")

            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            plot_actual_vs_predicted(
                y_test,
                y_pred,
                seed=seed,
                model_name=name,
            )

            metrics = {}

            for i, emotion in enumerate(emotions):
                metrics[emotion] = regression_metrics(
                    y_test[:, i],
                    y_pred[:, i],
                )

                for metric in metric_names:
                    metrics_history[name][emotion][metric].append(
                        metrics[emotion][metric]
                    )

                print(
                    f"  {emotion}: "
                    f"MAE={metrics[emotion]['MAE']:.4f}, "
                    f"RMSE={metrics[emotion]['RMSE']:.4f}, "
                    f"R2={metrics[emotion]['R2']:.4f}, "
                    f"CCC={metrics[emotion]['CCC']:.4f}, "
                    f"Pearson={metrics[emotion]['Pearson']:.4f}, "
                    f"Spearman={metrics[emotion]['Spearman']:.4f}, "
                    f"Bias={metrics[emotion]['Bias']:.4f}"
                )

            avg_metrics = {
                metric: np.mean([
                    metrics[emotion][metric]
                    for emotion in emotions
                ])
                for metric in metric_names
            }

            if accuracy_fn is not None:
                accuracy_metrics = accuracy_fn.by_clips(
                    y_test,
                    y_pred,
                )

                for emotion in emotions:
                    accuracy_history[name][emotion].append(
                        accuracy_metrics[emotion]["accuracy"]
                    )
            else:
                accuracy_metrics = None

            for metric in metric_names:
                metrics_history_avg[name][metric].append(
                    avg_metrics[metric]
                )

            results[name] = {
                "model": model,
                "pred": y_pred,
                "metrics": metrics,
                "avg_metrics": avg_metrics,
                "accuracy": accuracy_metrics,
            }

        results_per_seed[seed] = results

    summary = {}

    print("\n" + "=" * 90)
    print("СРЕДНИЕ РЕЗУЛЬТАТЫ ПО ВСЕМ СИДАМ")
    print("=" * 90)

    for name in model_names:
        summary[name] = {}

        print(f"\n{name}:")

        for emotion in emotions:
            summary[name][emotion] = {}

            print(f"  {emotion}:")

            for metric in metric_names:
                values = np.asarray(
                    metrics_history[name][emotion][metric]
                )

                mean = np.mean(values)
                std = np.std(values, ddof=1) if len(values) > 1 else 0.0

                summary[name][emotion][metric] = {
                    "mean": mean,
                    "std": std,
                }

                print(
                    f"    {metric}: "
                    f"{mean:.4f} ± {std:.4f}"
                )
            if accuracy_fn is not None:
                acc_values = np.asarray(
                    accuracy_history[name][emotion]
                )

                acc_mean = np.mean(acc_values)
                acc_std = (
                    np.std(acc_values, ddof=1)
                    if len(acc_values) > 1 else 0.0
                )

                summary[name][emotion]["Accuracy"] = {
                    "mean": acc_mean,
                    "std": acc_std,
                }

                print(
                    f"    Accuracy (threshold={accuracy_fn.threshold}): "
                    f"{acc_mean:.3f}% ± {acc_std:.3f}"
                )

        summary[name]["Average"] = {}

        print("  Average:")

        for metric in metric_names:
            values = np.asarray(metrics_history_avg[name][metric])

            mean = np.mean(values)
            std = np.std(values, ddof=1) if len(values) > 1 else 0.0

            summary[name]["Average"][metric] = {
                "mean": mean,
                "std": std,
            }

            print(
                f"    {metric}: "
                f"{mean:.4f} ± {std:.4f}"
            )

    print("\n" + "=" * 115)
    print("СРАВНЕНИЕ МОДЕЛЕЙ РЕГРЕССИИ")
    print("=" * 115)

    print(
        f"{'Модель':<15} | "
        f"{'Avg MAE':<19} | "
        f"{'Avg RMSE':<19} | "
        f"{'Avg R2':<19} | "
        f"{'Val R2':<19} | "
        f"{'Aro R2':<19}"
    )

    print("-" * 115)

    for name, result in sorted(
        summary.items(),
        key=lambda item: item[1]["Average"]["RMSE"]["mean"],
    ):
        avg = result["Average"]

        val_r2 = result["Valence"]["R2"]
        aro_r2 = result["Arousal"]["R2"]

        print(
            f"{name:<15} | "
            f"{avg['MAE']['mean']:.4f} ± {avg['MAE']['std']:.4f} | "
            f"{avg['RMSE']['mean']:.4f} ± {avg['RMSE']['std']:.4f} | "
            f"{avg['R2']['mean']:.4f} ± {avg['R2']['std']:.4f} | "
            f"{val_r2['mean']:.4f} ± {val_r2['std']:.4f} | "
            f"{aro_r2['mean']:.4f} ± {aro_r2['std']:.4f}"
        )

    return results_per_seed, summary

if __name__ == "__main__":
    set_seed(42)
    experiment_name = "exp_1"
    max_num_clips = 0  # загружайте только часть данных для отладки кода
    use_dump = False  # используйте dump для быстрой загрузки рассчитанных фич из файла

    # dataset dir
    base_dir = Path("/content/INT/data/OMGEmotionChallenge")
    train_dataset_root = (base_dir / "omg_TrainVideos/frames")
    train_file_list = (
        base_dir/ "omg_TrainVideos/train_data_with_landmarks.txt")
    test_dataset_root = (
        base_dir / "omg_ValidVideos/frames")
    test_file_list = (
        base_dir/ "omg_ValidVideos/valid_data_with_landmarks.txt")


    if not use_dump:
        # load dataset
        train_data = get_data(train_dataset_root, train_file_list, max_num_clips=1000)
        test_data = get_data(test_dataset_root, test_file_list, max_num_clips=250)

        # get features
        train_feat, train_targets, train_clip_feat, train_va_targets = calc_features(train_data)
        test_feat, test_targets, test_clip_feat, test_va_targets = calc_features(test_data)

        accuracy_fn = Accuracy(test_data, experiment_name=experiment_name)
        accuracy_va = AccuracyRegression(test_data, threshold=0.1)
        # with open(experiment_name + '.pickle', 'wb') as f:
        #    pickle.dump([train_feat, train_targets, test_feat, test_targets, accuracy_fn], f, protocol=2)
    else:
        with open(experiment_name + ".pickle", "rb") as f:
            train_feat, train_targets, test_feat, test_targets, accuracy_fn = pickle.load(
                f
            )
#     train_class_counts = count_clips_by_class(
#     train_data, "Train"
# )

#     test_class_counts = count_clips_by_class(
#         test_data, "Validation"
#     )
    # run classifiers
    classification( train_feat, test_feat, train_targets, test_targets, accuracy_fn=accuracy_fn, pca_dim=0)
    #regression(train_clip_feat, test_clip_feat, train_va_targets, test_va_targets, accuracy_fn=accuracy_va)
