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
from collections import Counter
import soundfile as sf
import matplotlib.pyplot as plt
import os
import pandas as pd
from sklearn.metrics import confusion_matrix
from mlp_optuna_addition import optimize_mlp_optuna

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
def plot_confusion_matrices(
    y_true,
    y_pred,
    labels,
    target_names=None,
    model_name="classifier",
    seed=None,
    output_dir="evaluation_plots"
):
    if target_names is None or len(target_names) != len(labels):
        class_names = [str(x) for x in labels]
    else:
        class_names = list(target_names)

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    # Нормирование по строкам
    row_sums = cm.sum(axis=1, keepdims=True)

    cm_norm = np.divide(
        cm.astype(float),
        row_sums,
        out=np.zeros_like(cm, dtype=float),
        where=row_sums != 0
    )

    save_dir = Path(output_dir) / model_name.lower().replace(" ", "_")
    save_dir.mkdir(parents=True, exist_ok=True)

    suffix = f"_seed_{seed}" if seed is not None else ""

    matrices = [
        (cm, "Матрица ошибок", f"confusion_matrix{suffix}.png", False),
        (cm_norm, "Нормированная матрица ошибок",
         f"confusion_matrix_normalized{suffix}.png", True)
    ]

    for matrix, title, filename, normalized in matrices:

        fig, ax = plt.subplots(figsize=(8, 6))

        im = ax.imshow(matrix, cmap="Blues")

        fig.colorbar(im, ax=ax)

        ax.set_xticks(np.arange(len(class_names)))
        ax.set_yticks(np.arange(len(class_names)))

        ax.set_xticklabels(class_names, rotation=45, ha="right")
        ax.set_yticklabels(class_names)

        ax.set_xlabel("Предсказанный класс")
        ax.set_ylabel("Истинный класс")
        ax.set_title(f"{title} — {model_name}")

        threshold = matrix.max() / 2

        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):

                value = matrix[i, j]

                text = f"{value:.2%}" if normalized else str(int(value))

                ax.text(
                    j, i, text,
                    ha="center",
                    va="center",
                    color="white" if value > threshold else "black"
                )

        fig.tight_layout()

        fig.savefig(
            save_dir / filename,
            dpi=200,
            bbox_inches="tight"
        )

        plt.show()
        plt.close(fig)

    # Сохранение матриц в CSV
    pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names
    ).to_csv(save_dir / f"confusion_matrix{suffix}.csv")

    pd.DataFrame(
        cm_norm,
        index=class_names,
        columns=class_names
    ).to_csv(save_dir / f"confusion_matrix_normalized{suffix}.csv")

    return cm, cm_norm

def calculate_tolerance_metrics(y_true, y_pred, tolerance):

    y_true = np.asarray(y_true).reshape(-1, 2)
    y_pred = np.asarray(y_pred).reshape(-1, 2)

    emotions = ["Valence", "Arousal"]

    results = {}

    for i, emotion in enumerate(emotions):

        valid = (
            np.isfinite(y_true[:, i]) &
            np.isfinite(y_pred[:, i])
        )

        errors = np.abs(
            y_true[valid, i] - y_pred[valid, i]
        )

        within = errors <= tolerance

        count = int(within.sum())
        total = int(valid.sum())

        percentage = count / total * 100 if total else np.nan

        results[emotion] = {
            "within_tolerance_count": count,
            "total_count": total,
            "within_tolerance_percent": percentage
        }

    return results

def plot_regression_scatter(
    y_true,
    y_pred,
    model_name="regressor",
    seed=None,
    tolerance=0.1,
    output_dir="evaluation_plots"
):

    y_true = np.asarray(y_true).reshape(-1, 2)
    y_pred = np.asarray(y_pred).reshape(-1, 2)

    emotions = ["Valence", "Arousal"]

    save_dir = Path(output_dir) / model_name.lower().replace(" ", "_")
    save_dir.mkdir(parents=True, exist_ok=True)

    for i, emotion in enumerate(emotions):

        valid = (
            np.isfinite(y_true[:, i]) &
            np.isfinite(y_pred[:, i])
        )

        true = y_true[valid, i]
        pred = y_pred[valid, i]

        if len(true) == 0:
            continue

        error = np.abs(true - pred)

        mae = mean_absolute_error(true, pred)

        rmse = np.sqrt(mean_squared_error(true, pred))

        r2 = r2_score(true, pred) if len(true) > 1 else np.nan

        tolerance_percent = np.mean(error <= tolerance) * 100

        # Границы графика
        min_value = min(true.min(), pred.min())
        max_value = max(true.max(), pred.max())

        margin = max(
            (max_value - min_value) * 0.05,
            tolerance * 0.1,
            1e-3
        )

        lower = min_value - tolerance - margin
        upper = max_value + tolerance + margin

        line = np.linspace(lower, upper, 200)

        fig, ax = plt.subplots(figsize=(7, 7))

        ax.scatter(
            true,
            pred,
            alpha=0.55,
            s=25
        )

        # Идеальное совпадение
        ax.plot(
            line,
            line,
            "--",
            label="Идеальное совпадение"
        )

        # Границы допуска
        ax.plot(
            line,
            line + tolerance,
            ":",
            label=f"Допуск ±{tolerance}"
        )

        ax.plot(
            line,
            line - tolerance,
            ":"
        )

        ax.set_xlim(lower, upper)
        ax.set_ylim(lower, upper)

        ax.set_aspect("equal", adjustable="box")

        ax.set_xlabel(f"Истинное значение {emotion}")
        ax.set_ylabel(f"Предсказанное значение {emotion}")

        ax.set_title(
            f"{emotion}\n"
            f"MAE={mae:.3f}, RMSE={rmse:.3f}, "
            f"R²={r2:.3f}\n"
            f"Попадание в допуск: {tolerance_percent:.2f}%"
        )

        ax.grid(alpha=0.3)
        ax.legend()

        fig.tight_layout()

        suffix = f"_seed_{seed}" if seed is not None else ""

        fig.savefig(
            save_dir / f"{emotion.lower()}_scatter{suffix}.png",
            dpi=200,
            bbox_inches="tight"
        )

        plt.show()
        plt.close(fig)

        print(
            f"{emotion}: MAE={mae:.4f}, "
            f"RMSE={rmse:.4f}, R2={r2:.4f}, "
            f"допуск={tolerance_percent:.2f}%"
        )

def resolve_audio_path(wav_rel_path, audio_roots=None):
    """Поиск аудиофайла по относительному или абсолютному пути."""

    if wav_rel_path is None:
        raise FileNotFoundError("Не указан путь к аудиофайлу")

    path = Path(str(wav_rel_path).strip().replace("\\", "/"))

    candidates = [path]

    if not path.is_absolute():
        for root in (audio_roots or []):
            candidates.append(Path(root) / path)

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    raise FileNotFoundError(f"Аудиофайл не найден: {wav_rel_path}")


def analyze_audio_file(
    audio_path,
    silence_threshold_db=-50,
    frame_ms=20
):
    """
    Анализ одного аудиофайла.

    silence_threshold_db — порог определения тишины в dBFS.
    frame_ms — размер анализируемого аудиофрагмента в миллисекундах.
    """

    audio, sr = sf.read(
        audio_path,
        dtype="float32",
        always_2d=True
    )

    if len(audio) == 0:
        raise ValueError("Пустой аудиофайл")

    if not np.isfinite(audio).all():
        raise ValueError("Аудиофайл содержит NaN или Inf")

    duration = len(audio) / sr

    # Среднеквадратичная амплитуда
    rms = np.sqrt(np.mean(audio ** 2))

    # Пиковая амплитуда
    peak = np.max(np.abs(audio))

    # Уровень сигнала в dBFS
    rms_dbfs = 20 * np.log10(max(rms, 1e-12))
    peak_dbfs = 20 * np.log10(max(peak, 1e-12))

    # DC Offset
    dc_offset = np.mean(audio)

    # Доля отсчётов, близких к максимальной амплитуде
    clipping_ratio = np.mean(np.abs(audio) >= 0.999)

    # Преобразование в моносигнал для дополнительных характеристик
    mono = np.mean(audio, axis=1)

    # Zero-Crossing Rate
    zcr = (
        np.mean(mono[:-1] * mono[1:] < 0)
        if len(mono) > 1 else 0.0
    )

    # Расчёт RMS для отдельных временных кадров
    frame_length = max(1, int(sr * frame_ms / 1000))

    # Дополняем последний кадр нулями при необходимости
    padding = (-len(mono)) % frame_length

    if padding:
        mono = np.pad(mono, (0, padding))

    frames = mono.reshape(-1, frame_length)

    frame_rms = np.sqrt(
        np.mean(frames ** 2, axis=1)
    )

    # Определение тишины по порогу dBFS
    silence_threshold = 10 ** (silence_threshold_db / 20)

    silence_ratio = np.mean(
        frame_rms < silence_threshold
    )

    info = sf.info(audio_path)

    return {
        "duration_sec": duration,
        "sample_rate": sr,
        "channels": audio.shape[1],
        "format": info.format,
        "subtype": info.subtype,
        "file_size_mb": os.path.getsize(audio_path) / (1024 ** 2),

        "peak_amplitude": peak,
        "peak_dbfs": peak_dbfs,
        "rms": rms,
        "rms_dbfs": rms_dbfs,

        "silence_ratio": silence_ratio,
        "clipping_ratio": clipping_ratio,

        "zero_crossing_rate": zcr,
        "dc_offset": dc_offset,
    }

def analyze_audio_dataset(
    data,
    split_name="Dataset",
    audio_roots=None
):
    rows = []
    errors = []

    for clip in tqdm(data, desc=f"Audio analysis: {split_name}"):

        try:
            audio_path = resolve_audio_path(
                clip.wav_rel_path,
                audio_roots
            )

            stats = analyze_audio_file(audio_path)

            stats.update({
                "wav_rel_path": str(clip.wav_rel_path),
                "labels": clip.labels,
                "text_labels": clip.text_labels,
                "valence": clip.valence,
                "arousal": clip.arousal,
            })

            rows.append(stats)

        except Exception as e:
            errors.append({
                "wav_rel_path": str(clip.wav_rel_path),
                "error": str(e)
            })

    df = pd.DataFrame(rows)
    errors_df = pd.DataFrame(errors)

    print("\n" + "=" * 70)
    print(f"Анализ аудиоданных: {split_name}")
    print("=" * 70)

    print(f"Всего клипов: {len(data)}")
    print(f"Успешно обработано: {len(df)}")
    print(f"Ошибок обработки: {len(errors_df)}")

    if df.empty:
        print("Нет успешно обработанных аудиофайлов")
        return df

    # Основные статистические характеристики
    numeric_columns = [
        "duration_sec",
        "sample_rate",
        "channels",
        "file_size_mb",
        "peak_amplitude",
        "peak_dbfs",
        "rms",
        "rms_dbfs",
        "silence_ratio",
        "clipping_ratio",
        "zero_crossing_rate",
        "dc_offset",
    ]

    print("\nОсновные статистические характеристики:")
    print(
        df[numeric_columns]
        .describe(percentiles=[0.25, 0.5, 0.75])
        .round(4)
        .to_string()
    )

    # Распределение по частоте дискретизации
    print("\nРаспределение по частоте дискретизации:")
    print(df["sample_rate"].value_counts().sort_index())

    # Распределение по количеству каналов
    print("\nРаспределение по количеству каналов:")
    print(df["channels"].value_counts().sort_index())

    # Статистика по эмоциональным классам
    class_stats = df.groupby(
        ["labels", "text_labels"],
        dropna=False
    ).agg(
        clips=("duration_sec", "count"),
        mean_duration=("duration_sec", "mean"),
        mean_rms_dbfs=("rms_dbfs", "mean"),
        mean_silence_ratio=("silence_ratio", "mean"),
        mean_zcr=("zero_crossing_rate", "mean"),
    ).reset_index()

    print("\nСтатистика по эмоциональным классам:")
    print(class_stats.round(4).to_string(index=False))

    # Сохранение результатов
    df.to_csv(
        f"audio_analysis_{split_name}.csv",
        index=False
    )

    class_stats.to_csv(
        f"audio_analysis_{split_name}_by_class.csv",
        index=False
    )

    errors_df.to_csv(
        f"audio_analysis_{split_name}_errors.csv",
        index=False
    )

    return df

def plot_audio_analysis(
    df,
    split_name="Dataset",
    output_dir="audio_analysis_plots"
):
    if df.empty:
        print("Нет данных для построения графиков")
        return

    # Создание отдельной директории для каждой выборки
    save_dir = Path(output_dir) / split_name.lower().replace(" ", "_")
    save_dir.mkdir(parents=True, exist_ok=True)

    plots = [
        (
            "duration_sec",
            "Продолжительность аудиозаписей",
            "Секунды"
        ),
        (
            "rms_dbfs",
            "Распределение RMS",
            "dBFS"
        ),
        (
            "peak_dbfs",
            "Распределение пиковой амплитуды",
            "dBFS"
        ),
        (
            "silence_ratio",
            "Доля тишины",
            "Доля"
        ),
        (
            "clipping_ratio",
            "Доля клиппинга",
            "Доля"
        ),
        (
            "zero_crossing_rate",
            "Zero-Crossing Rate",
            "ZCR"
        ),
    ]

    # Построение и сохранение гистограмм
    for column, title, xlabel in plots:

        fig, ax = plt.subplots(figsize=(8, 4))

        values = pd.to_numeric(
            df[column],
            errors="coerce"
        ).dropna()

        ax.hist(values, bins=30)

        ax.set_title(f"{title} — {split_name}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Количество клипов")
        ax.grid(alpha=0.3)

        fig.tight_layout()

        # Сохранение графика
        save_path = save_dir / f"{column}.png"

        fig.savefig(
            save_path,
            dpi=200,
            bbox_inches="tight"
        )

        plt.show()
        plt.close(fig)

        print(f"Сохранён график: {save_path}")

    # Распределение частоты дискретизации
    fig, ax = plt.subplots(figsize=(8, 4))

    df["sample_rate"].value_counts().sort_index().plot(
        kind="bar",
        ax=ax
    )

    ax.set_title(f"Частота дискретизации — {split_name}")
    ax.set_xlabel("Частота дискретизации, Гц")
    ax.set_ylabel("Количество клипов")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    save_path = save_dir / "sample_rate.png"

    fig.savefig(
        save_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)

    print(f"Сохранён график: {save_path}")

    print(f"\nВсе графики сохранены в: {save_dir.resolve()}")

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
    output_dir="evaluation_plots"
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
        # Матрицы ошибок для лучшего seed по Macro-F1
    plot_confusion_matrices(
        y_test,
        best_pred,
        labels=accuracy_fn.labels,
        target_names=accuracy_fn.target_names,
        model_name=classifier,
        seed=best_seed,
        output_dir=output_dir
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
        "within_tolerance_percent": f"Within tolerance ±{threshold} (%)",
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
    tolerance=None,
    output_dir="evaluation_plots"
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
    if tolerance is None:
        tolerance = float(accuracy_fn.threshold)

    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Некорректное значение tolerance")
    X_train[~np.isfinite(X_train)] = np.nan
    X_test[~np.isfinite(X_test)] = np.nan

    results_per_seed = {}
    models_per_seed = {}
    predictions_per_seed = {}

    emotions = ["Valence", "Arousal"]
    tolerance_rows = []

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
                        alpha=1e-4,
                        batch_size=256,
                        learning_rate_init=1e-4,
                        max_iter=400,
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
        # Подсчёт попаданий в допуск
        tolerance_metrics = calculate_tolerance_metrics(
            y_test,
            pred,
            tolerance
        )

        for emotion in emotions:

            metrics = tolerance_metrics[emotion]

            accuracy_metrics[emotion]["within_tolerance_percent"] = (
                metrics["within_tolerance_percent"]
            )

            tolerance_rows.append({
                "Model": model_type,
                "Seed": seed,
                "Emotion": emotion,
                "Tolerance": tolerance,
                "Within tolerance": metrics["within_tolerance_count"],
                "Total": metrics["total_count"],
                "Within tolerance (%)": metrics["within_tolerance_percent"]
            })

            print(
                f"{emotion}: "
                f"попадание в допуск ±{tolerance}: "
                f"{metrics['within_tolerance_count']}/"
                f"{metrics['total_count']} "
                f"({metrics['within_tolerance_percent']:.2f}%)"
            )
        results_per_seed[seed] = accuracy_metrics
        models_per_seed[seed] = model
        predictions_per_seed[seed] = pred

    # Итоговая таблица AccuracyRegression
    table = make_regression_accuracy_table(
        results_per_seed,
        model_type,
        tolerance,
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

    # Сохранение статистики попадания в допуск
    save_dir = (
        Path(output_dir) /
        model_type.lower().replace(" ", "_")
    )

    save_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(tolerance_rows).to_csv(
        save_dir / "tolerance_metrics_by_seed.csv",
        index=False
    )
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
    # Scatter plot для лучшей модели
    plot_regression_scatter(
        y_test,
        best_pred,
        model_name=model_type,
        seed=best_seed,
        tolerance=tolerance,
        output_dir=output_dir
    )
    return best_model, best_pred


if __name__ == "__main__":
    experiment_name, max_num_clips, use_dump = "exp_1", 0, False
    task_type = "regression"  # "classification", "regression"
    set_seed(42)
    opensmile_root_dir = Path("/content/opensmile-2.3.0")
    opensmile_config_path = opensmile_root_dir / "config/avec2013.conf"

    base_dir = Path("/content/INT/data/OMGEmotionChallenge")
    train_root, test_root = base_dir / "omg_TrainVideos/frames", base_dir / "omg_ValidVideos/frames"
    train_list, test_list = base_dir / "omg_TrainVideos/train_data_with_landmarks.txt", base_dir / "omg_ValidVideos/valid_data_with_landmarks.txt"

    dump_path = Path(f"{experiment_name}_{task_type}.pickle")
    if not use_dump:
        # Загрузка данных
        train_data = get_data(
            train_root,
            train_list,
            max_num_clips
        )

        test_data = get_data(
            test_root,
            test_list,
            max_num_clips
        )

        # train_audio_stats = analyze_audio_dataset(
        #     train_data,
        #     split_name="train",
        #     audio_roots=[base_dir, train_root.parent]
        # )

        # test_audio_stats = analyze_audio_dataset(
        #     test_data,
        #     split_name="validation",
        #     audio_roots=[base_dir, test_root.parent]
        # )

        # plot_audio_analysis(train_audio_stats, "Train")
        # plot_audio_analysis(test_audio_stats, "Validation")

        train_feat, train_y, train_data = calc_features(
            train_data,
            opensmile_root_dir,
            opensmile_config_path,
            task_type
        )

        test_feat, test_y, test_data = calc_features(
            test_data,
            opensmile_root_dir,
            opensmile_config_path,
            task_type
        )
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
        # regression(train_feat, test_feat, train_y, test_y, accuracy_fn, model_type="extra_trees")
        # regression(train_feat, test_feat, train_y, test_y, accuracy_fn, model_type="svr")
        # regression(train_feat, test_feat, train_y, test_y, accuracy_fn, model_type="Random Forest")
        # regression(train_feat, test_feat, train_y, test_y, accuracy_fn, model_type="Ridge")
        regression(train_feat, test_feat, train_y, test_y, accuracy_fn, model_type="MLP")