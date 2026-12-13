import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
import pandas as pd
from scipy.stats import pearsonr

def calculate_tolerance_metrics(
    targets,
    predict,
    threshold=0.1,
    target_names=("Valence", "Arousal")
):
    targets = np.asarray(targets, dtype=np.float32).reshape(-1, 2)
    predict = np.asarray(predict, dtype=np.float32).reshape(-1, 2)

    if targets.shape != predict.shape:
        raise ValueError(
            f"Размеры targets и predict не совпадают: "
            f"{targets.shape} != {predict.shape}"
        )

    results = {}

    for i, name in enumerate(target_names):

        valid = (
            np.isfinite(targets[:, i]) &
            np.isfinite(predict[:, i])
        )

        errors = np.abs(
            targets[valid, i] - predict[valid, i]
        )

        within = errors <= threshold

        count = int(within.sum())
        total = len(errors)

        results[name] = {
            "within_tolerance": count,
            "total": total,
            "outside_tolerance": total - count,
            "accuracy": count / total * 100 if total else np.nan
        }

    return results


def print_tolerance_metrics(
    targets,
    predict,
    threshold=0.1,
    target_names=("Valence", "Arousal"),
    level="clips"
):
    metrics = calculate_tolerance_metrics(
        targets,
        predict,
        threshold,
        target_names
    )

    for i, name in enumerate(target_names):

        valid = (
            np.isfinite(targets[:, i]) &
            np.isfinite(predict[:, i])
        )

        errors = np.abs(
            targets[valid, i] - predict[valid, i]
        )

        excess_errors = errors[errors > threshold] - threshold

        error_mean = (
            excess_errors.mean()
            if len(excess_errors) else 0.0
        )

        error_std = (
            excess_errors.std()
            if len(excess_errors) > 1 else 0.0
        )

        result = metrics[name]

        print(f"{name}:")
        print(
            f"   Accuracy per {level}: "
            f"{result['accuracy']:.3f}%"
        )
        print(
            f"   Within tolerance: "
            f"{result['within_tolerance']}/"
            f"{result['total']}"
        )
        print(
            f"   Outside tolerance: "
            f"{result['outside_tolerance']}"
        )
        print(
            f"   Excess error: "
            f"mean={error_mean:.3f}, std={error_std:.3f}"
        )

    print("---------\n")

    return metrics


def plot_regression_scatter(
    targets,
    predict,
    threshold=0.1,
    target_names=("Valence", "Arousal"),
    model_name="regressor",
    seed=None,
    level="clips",
    output_dir="evaluation_plots"
):
    targets = np.asarray(targets, dtype=float).reshape(-1, 2)
    predict = np.asarray(predict, dtype=float).reshape(-1, 2)

    save_dir = (
        Path(output_dir) /
        model_name.lower().replace(" ", "_")
    )
    save_dir.mkdir(parents=True, exist_ok=True)

    suffix = f"_seed_{seed}" if seed is not None else ""

    for i, name in enumerate(target_names):

        valid = (
            np.isfinite(targets[:, i]) &
            np.isfinite(predict[:, i])
        )

        true = targets[valid, i]
        pred = predict[valid, i]

        if len(true) == 0:
            continue

        errors = np.abs(true - pred)

        mae = mean_absolute_error(true, pred)

        rmse = np.sqrt(
            mean_squared_error(true, pred)
        )

        r2 = (
            r2_score(true, pred)
            if len(true) > 1 else np.nan
        )

        tolerance_accuracy = np.mean(
            errors <= threshold
        ) * 100

        lower = min(true.min(), pred.min()) - threshold
        upper = max(true.max(), pred.max()) + threshold

        line = np.linspace(lower, upper, 200)

        fig, ax = plt.subplots(figsize=(7, 7))

        ax.scatter(
            true,
            pred,
            alpha=0.5,
            s=25,
            label="Предсказания"
        )

        # Идеальная линия
        ax.plot(
            line,
            line,
            "--",
            label="Идеальное совпадение"
        )

        # Область допустимой ошибки
        ax.fill_between(
            line,
            line - threshold,
            line + threshold,
            alpha=0.15,
            label=f"Допуск ±{threshold}"
        )

        ax.set_xlim(lower, upper)
        ax.set_ylim(lower, upper)
        ax.set_aspect("equal", adjustable="box")

        ax.set_xlabel(f"Истинное значение {name}")
        ax.set_ylabel(f"Предсказанное значение {name}")

        ax.set_title(
            f"{name} ({level})\n"
            f"MAE={mae:.3f}, RMSE={rmse:.3f}, "
            f"R²={r2:.3f}\n"
            f"Accuracy@{threshold}={tolerance_accuracy:.2f}%"
        )

        ax.grid(alpha=0.3)
        ax.legend()

        fig.tight_layout()

        save_path = (
            save_dir /
            f"{name.lower()}_scatter_{level}{suffix}.png"
        )

        fig.savefig(
            save_path,
            dpi=200,
            bbox_inches="tight"
        )

        #plt.show()
        plt.close(fig)

        print(f"Сохранён график: {save_path}")


def plot_regression_confusion_matrices(
    targets,
    predict,
    target_names=("Valence", "Arousal"),
    n_bins=5,
    model_name="regressor",
    seed=None,
    level="clips",
    output_dir="evaluation_plots"
):
    targets = np.asarray(targets, dtype=float).reshape(-1, 2)
    predict = np.asarray(predict, dtype=float).reshape(-1, 2)

    if targets.shape != predict.shape:
        raise ValueError("Размеры targets и predict не совпадают")

    if n_bins < 2:
        raise ValueError("n_bins должен быть не меньше 2")

    save_dir = (
        Path(output_dir) /
        model_name.lower().replace(" ", "_")
    )
    save_dir.mkdir(parents=True, exist_ok=True)

    suffix = f"_seed_{seed}" if seed is not None else ""

    for i, name in enumerate(target_names):

        valid = (
            np.isfinite(targets[:, i]) &
            np.isfinite(predict[:, i])
        )

        true = targets[valid, i]
        pred = predict[valid, i]

        if len(true) == 0:
            continue

        # Интервалы определяются по диапазону значений
        min_value = min(true.min(), pred.min())
        max_value = max(true.max(), pred.max())

        if np.isclose(min_value, max_value):
            min_value -= 0.5
            max_value += 0.5

        edges = np.linspace(
            min_value,
            max_value,
            n_bins + 1
        )

        # Преобразование непрерывных значений в интервалы
        true_bins = np.clip(
            np.digitize(true, edges[1:-1]),
            0,
            n_bins - 1
        )

        pred_bins = np.clip(
            np.digitize(pred, edges[1:-1]),
            0,
            n_bins - 1
        )

        labels = np.arange(n_bins)

        class_names = [
            f"[{edges[j]:.2f}, {edges[j + 1]:.2f}]"
            for j in range(n_bins)
        ]

        cm = confusion_matrix(
            true_bins,
            pred_bins,
            labels=labels
        )

        # Нормирование по истинным классам
        row_sums = cm.sum(axis=1, keepdims=True)

        cm_norm = np.divide(
            cm.astype(float),
            row_sums,
            out=np.zeros_like(cm, dtype=float),
            where=row_sums != 0
        )

        matrices = [
            (
                cm,
                "Абсолютные значения",
                f"confusion_matrix_{name.lower()}_{level}{suffix}.png",
                False
            ),
            (
                cm_norm,
                "Нормированные значения",
                f"confusion_matrix_normalized_{name.lower()}_{level}{suffix}.png",
                True
            )
        ]

        for matrix, title, filename, normalized in matrices:

            fig, ax = plt.subplots(figsize=(8, 7))

            im = ax.imshow(matrix, cmap="Blues")

            fig.colorbar(im, ax=ax)

            ax.set_xticks(labels)
            ax.set_yticks(labels)

            ax.set_xticklabels(class_names, rotation=45, ha="right")
            ax.set_yticklabels(class_names)

            ax.set_xlabel("Предсказанный интервал")
            ax.set_ylabel("Истинный интервал")

            ax.set_title(f"{name}: {title} ({level})")

            color_threshold = matrix.max() / 2

            for row in range(n_bins):
                for col in range(n_bins):

                    value = matrix[row, col]

                    text = (
                        f"{value:.1%}"
                        if normalized
                        else str(int(value))
                    )

                    ax.text(
                        col,
                        row,
                        text,
                        ha="center",
                        va="center",
                        color=(
                            "white"
                            if value > color_threshold
                            else "black"
                        )
                    )

            fig.tight_layout()

            save_path = save_dir / filename

            fig.savefig(
                save_path,
                dpi=200,
                bbox_inches="tight"
            )

            #plt.show()
            plt.close(fig)

        # Сохранение числовых матриц
        pd.DataFrame(
            cm,
            index=class_names,
            columns=class_names
        ).to_csv(
            save_dir /
            f"confusion_matrix_{name.lower()}_{level}{suffix}.csv"
        )

        pd.DataFrame(
            cm_norm,
            index=class_names,
            columns=class_names
        ).to_csv(
            save_dir /
            f"confusion_matrix_normalized_{name.lower()}_{level}{suffix}.csv"
        )
class Accuracy:
    def __init__(self, data, threshold=0.1):
        super().__init__()
        self.data = data
        self.threshold = threshold

        self.target_all = [[sample.valence, sample.arousal] for sample in self.data]
        self.target_all = np.asarray(self.target_all, dtype=np.float32)

        idx = self.data[0].idx
        valence_per_clip, arousal_per_clip = [], []
        self.target_clips = []
        for sample in self.data:
            if idx != sample.idx:
                self.target_clips.append(
                    [np.mean(valence_per_clip), np.mean(arousal_per_clip)]
                )
                valence_per_clip, arousal_per_clip = [], []
                idx = sample.idx
            valence_per_clip.append(sample.valence)
            arousal_per_clip.append(sample.arousal)
        self.target_clips.append([np.mean(valence_per_clip), np.mean(arousal_per_clip)])
        self.target_clips = np.asarray(self.target_clips, dtype=np.float32)

        self.target_names = ["Valence", "Arousal"]

    def calc_ccc(self, targets, predict):
        true_mean = np.mean(targets)
        pred_mean = np.mean(predict)
        rho, _ = pearsonr(predict, targets)
        std_predictions = np.std(predict)
        std_gt = np.std(targets)
        ccc = (
            2
            * rho
            * std_gt
            * std_predictions
            / (std_predictions**2 + std_gt**2 + (pred_mean - true_mean) ** 2)
        )
        return ccc
    def aggregate_predictions_by_clips(self, predict):

        predict = np.asarray(predict, dtype=np.float32).reshape(-1, 2)

        if len(predict) != len(self.data):
            raise ValueError(
                "Количество предсказаний не совпадает "
                "с количеством объектов data"
            )

        predict_clips = []

        current_idx = self.data[0].idx
        valence, arousal = [], []

        for sample, pred in zip(self.data, predict):

            if current_idx != sample.idx:

                predict_clips.append([
                    np.mean(valence),
                    np.mean(arousal)
                ])

                valence, arousal = [], []
                current_idx = sample.idx

            valence.append(pred[0])
            arousal.append(pred[1])

        predict_clips.append([
            np.mean(valence),
            np.mean(arousal)
        ])

        return np.asarray(predict_clips, dtype=np.float32)

    def plot_evaluation(
        self,
        predict,
        level="clips",
        model_name="regressor",
        seed=None,
        n_bins=5,
        output_dir="evaluation_plots"
    ):

        predict = np.asarray(predict, dtype=np.float32).reshape(-1, 2)

        if level == "frames":

            targets = self.target_all
            predictions = predict

        elif level == "clips":

            targets = self.target_clips
            predictions = self.aggregate_predictions_by_clips(
                predict
            )

        else:
            raise ValueError(
                "level должен быть 'frames' или 'clips'"
            )

        # Подсчёт попаданий в допуск
        metrics = print_tolerance_metrics(
            targets,
            predictions,
            threshold=self.threshold,
            target_names=self.target_names,
            level=level
        )

        # Scatter plot
        plot_regression_scatter(
            targets,
            predictions,
            threshold=self.threshold,
            target_names=self.target_names,
            model_name=model_name,
            seed=seed,
            level=level,
            output_dir=output_dir
        )

        # Матрицы ошибок
        plot_regression_confusion_matrices(
            targets,
            predictions,
            target_names=self.target_names,
            n_bins=n_bins,
            model_name=model_name,
            seed=seed,
            level=level,
            output_dir=output_dir
        )

        return metrics
    def by_frames(self, predict):

        predict = np.asarray(predict, dtype=np.float32).reshape(-1, 2)

        if len(predict) != len(self.target_all):
            raise ValueError("Несовпадение количества кадров")

        metrics = print_tolerance_metrics(
            self.target_all,
            predict,
            threshold=self.threshold,
            target_names=self.target_names,
            level="frames"
        )

        for i, name in enumerate(self.target_names):

            valid = (
                np.isfinite(self.target_all[:, i]) &
                np.isfinite(predict[:, i])
            )

            ccc = (
                self.calc_ccc(
                    self.target_all[valid, i],
                    predict[valid, i]
                )
                if valid.sum() > 1 else np.nan
            )

            print(
                f"{name}: CCC per frames = {ccc:.3f}"
            )

        print("---------\n")

        return [
            metrics[name]["accuracy"]
            for name in self.target_names
        ]

    def by_clips(self, predict):

        predict_clips = self.aggregate_predictions_by_clips(
            predict
        )

        if len(predict_clips) != len(self.target_clips):
            raise ValueError("Несовпадение количества клипов")

        metrics = print_tolerance_metrics(
            self.target_clips,
            predict_clips,
            threshold=self.threshold,
            target_names=self.target_names,
            level="clips"
        )
        self.plot_evaluation(
        predict,
        level="clips",
        model_name="extra_trees",
        seed=42,
        n_bins=5
    )
        return [
            metrics[name]["accuracy"]
            for name in self.target_names
        ]

    def __call__(self, targets, predict):
        self.by_frames(predict)
        return self.by_clips(predict)


class Accuracy3D:
    def __init__(self, data, depth, threshold=0.1):
        super().__init__()
        self.depth = depth
        self.threshold = threshold
        self.target_names = ["Valence", "Arousal"]

    def plot_evaluation(
        self,
        targets,
        predict,
        model_name="regressor",
        seed=None,
        n_bins=5,
        output_dir="evaluation_plots"
    ):

        targets = np.asarray(targets, dtype=np.float32).reshape(-1, 2)
        predict = np.asarray(predict, dtype=np.float32).reshape(-1, 2)

        # Подсчёт попаданий в допуск
        metrics = print_tolerance_metrics(
            targets,
            predict,
            threshold=self.threshold,
            target_names=self.target_names,
            level="clips"
        )

        # Scatter plot
        plot_regression_scatter(
            targets,
            predict,
            threshold=self.threshold,
            target_names=self.target_names,
            model_name=model_name,
            seed=seed,
            level="clips",
            output_dir=output_dir
        )

        # Матрицы ошибок
        plot_regression_confusion_matrices(
            targets,
            predict,
            target_names=self.target_names,
            n_bins=n_bins,
            model_name=model_name,
            seed=seed,
            level="clips",
            output_dir=output_dir
        )

        return metrics
    
    def by_clips(self, targets, predict):

        metrics = print_tolerance_metrics(
            targets,
            predict,
            threshold=self.threshold,
            target_names=self.target_names,
            level="clips"
        )
        self.plot_evaluation(
                predict,
                level="clips",
                model_name="extra_trees",
                seed=42,
                n_bins=5
            )
        return [
            metrics[name]["accuracy"]
            for name in self.target_names
        ]
   
    def __call__(self, targets, predict):
        return self.by_clips(targets, predict)
