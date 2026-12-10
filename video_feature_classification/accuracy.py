import matplotlib

matplotlib.use("Agg")
import itertools

from collections import Counter

import numpy as np
import torch
import matplotlib.pyplot as plt
import torch.nn.functional as F

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


class Accuracy:
    def __init__(self, data, experiment_name=""):
        super().__init__()
        self.data = []
        for clip in data:
            self.data.append([0] * len(clip.data_samples))
        self.experiment_name = experiment_name
        self.target_all = [sample.labels for clip in data for sample in clip.data_samples]
        self.target_all = np.asarray(self.target_all, dtype=np.int32)
        self.target_clips = [clip.labels for clip in data]
        self.target_clips = np.asarray(self.target_clips, dtype=np.int32)
        self.target_names = [
    "anger", "disgust", "fear", "happy",
    "neutral", "sad", "surprise"
]
        self.labels = list(range(7))
    def calculate_metrics(self, target, predict):
        return {
            "accuracy": accuracy_score(target, predict),

            "macro_precision": precision_score(
                target, predict,
                labels=self.labels,
                average="macro",
                zero_division=0,
            ),
            "macro_recall": recall_score(
                target, predict,
                labels=self.labels,
                average="macro",
                zero_division=0,
            ),
            "macro_f1": f1_score(
                target, predict,
                labels=self.labels,
                average="macro",
                zero_division=0,
            ),

            "weighted_precision": precision_score(
                target, predict,
                labels=self.labels,
                average="weighted",
                zero_division=0,
            ),
            "weighted_recall": recall_score(
                target, predict,
                labels=self.labels,
                average="weighted",
                zero_division=0,
            ),
            "weighted_f1": f1_score(
                target, predict,
                labels=self.labels,
                average="weighted",
                zero_division=0,
            ),
        }
    def plot_confusion_matrix(
        self, cm, classes, normalize=False, title="Confusion matrix", cmap=plt.cm.Blues
    ):
        """This function prints and plots the confusion matrix.

        Normalization can be applied by setting `normalize=True`.

        """
        if normalize:
            cm = cm.astype(float)
            cm = np.divide(
                cm,
                cm.sum(axis=1, keepdims=True),
                out=np.zeros_like(cm),
                where=cm.sum(axis=1, keepdims=True) != 0,
            )

        print(title + "\n", cm)

        plt.imshow(cm, interpolation="nearest", cmap=cmap)
        plt.title(title)
        plt.colorbar()
        tick_marks = np.arange(len(classes))
        plt.xticks(tick_marks, classes, rotation=45)
        plt.yticks(tick_marks, classes)

        fmt = ".2f" if normalize else "d"
        thresh = cm.max() / 2.0
        for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
            plt.text(
                j,
                i,
                format(cm[i, j], fmt),
                horizontalalignment="center",
                color="white" if cm[i, j] > thresh else "black",
            )

        plt.tight_layout()
        plt.ylabel("True label")
        plt.xlabel("Predicted label")

    def calc_cnf_matrix(self, target, predict):
        # Compute confusion matrix
        cnf_matrix = confusion_matrix(
        target,
        predict,
        labels=self.labels,
    )
        np.set_printoptions(precision=2)

        # Plot non-normalized confusion matrix
        title = "Confusion matrix"
        plt.figure()
        self.plot_confusion_matrix(cnf_matrix, classes=self.target_names, title=title)
        plt.savefig(self.experiment_name + "_" + title + ".png")

        # Plot normalized confusion matrix
        title = "Normalized confusion matrix"
        plt.figure()
        self.plot_confusion_matrix(
            cnf_matrix, classes=self.target_names, normalize=True, title=title
        )
        plt.savefig(self.experiment_name + "_" + title + ".png")

    def by_frames(self, predict):
        predict = np.asarray(predict, np.int32)

        assert self.target_all.shape[0] == predict.shape[0], \
            "Invalid predict!"

        print(
            classification_report(
                self.target_all,
                predict,
                labels=self.labels,
                target_names=self.target_names,
                zero_division=0,
            )
        )

        self.calc_cnf_matrix(self.target_all, predict)

        return self.calculate_metrics(self.target_all, predict)


    def by_clips(self, predict):
        predict = np.asarray(predict, np.int32)

        predict_clips = []
        idx = 0

        for samples_per_clip in self.data:
            pred = predict[idx:idx + len(samples_per_clip)]
            idx += len(samples_per_clip)

            # Голосование большинства кадров
            clip_prediction = np.bincount(
                pred,
                minlength=len(self.labels)
            ).argmax()

            predict_clips.append(clip_prediction)

        predict_clips = np.asarray(predict_clips, dtype=np.int32)

        assert self.target_clips.shape[0] == predict_clips.shape[0], \
            "Invalid predict!"

        print(
            classification_report(
                self.target_clips,
                predict_clips,
                labels=self.labels,
                target_names=self.target_names,
                zero_division=0,
            )
        )

        self.calc_cnf_matrix(self.target_clips, predict_clips)

        return self.calculate_metrics(self.target_clips, predict_clips)


class AccuracyRegression:
    def __init__(self, data, threshold=0.1):
        super().__init__()
        self.threshold = threshold
        self.target_clips = [[clip.valence, clip.arousal] for clip in data]
        self.target_clips = np.asarray(self.target_clips, dtype=np.float32)
        self.target_names = ["Valence", "Arousal"]

    def by_clips(self, targets, predict):
        targets = np.asarray(targets, dtype=np.float32)
        predict = np.asarray(predict, dtype=np.float32)

        assert targets.shape == predict.shape, \
            "Targets and predictions have different shapes!"

        result = {}

        for k, name in enumerate(self.target_names):
            target = targets[:, k]
            pred = predict[:, k]

            errors = np.abs(target - pred)

            accuracy = np.mean(errors < self.threshold) * 100

            excess_errors = np.maximum(errors - self.threshold, 0)
            excess_errors = excess_errors[excess_errors > 0]

            error_mean = (
                np.mean(excess_errors)
                if len(excess_errors) > 0 else 0.0
            )

            error_std = (
                np.std(excess_errors, ddof=1)
                if len(excess_errors) > 1 else 0.0
            )

            result[name] = {
                "accuracy": accuracy,
                "error_mean": error_mean,
                "error_std": error_std,
            }

            print(name + ":")
            print(f"   accuracy per clips: {accuracy:.3f}%")
            print(
                f"   error per clips: "
                f"mean={error_mean:.3f}, std={error_std:.3f}"
            )

        print("---------\n")

        return result

    def __call__(self, targets, predict):
        return self.by_clips(targets, predict)
