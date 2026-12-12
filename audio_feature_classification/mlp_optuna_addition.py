"""Optuna tuning helpers for the MLP models used in the OMG experiments.

Place this file next to the experiment script and import
``optimize_mlp_optuna`` from it.
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import optuna
from optuna.samplers import TPESampler
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.append("../")
from accuracy import Accuracy, AccuracyRegression


# Optuna categorical parameters must be scalar values, so architectures are
# represented by strings and converted to tuples when the model is created.
_MLP_ARCHITECTURES = {
    "256": (256),
    "128-64": (128, 64),
    "256-128": (256, 128),
    "256-128-64": (256, 128, 64),
    "128-64-32": (128, 64, 32),
}


def _flatten_metrics(metrics, prefix=""):
    """Flatten a nested Accuracy/AccuracyRegression result into scalar keys."""
    result = {}

    if not isinstance(metrics, dict):
        return result

    for key, value in metrics.items():
        name = f"{prefix}_{key}" if prefix else str(key)

        if isinstance(value, dict):
            result.update(_flatten_metrics(value, name))
            continue

        if isinstance(value, np.ndarray):
            if value.size != 1:
                continue
            value = value.item()
        elif isinstance(value, np.generic):
            value = value.item()

        if isinstance(value, (int, float, bool)):
            value = float(value)
            result[name] = value if np.isfinite(value) else None

    return result


def _to_jsonable(value):
    """Convert nested NumPy values to values supported by json.dump."""
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _build_mlp_pipeline(params, task_type, seed=42, pca_dim=0):
    """Build an MLP pipeline using the same preprocessing as the baseline."""
    hidden_layer_sizes = _MLP_ARCHITECTURES[params["architecture"]]

    common_mlp_params = {
        "hidden_layer_sizes": hidden_layer_sizes,
        "activation": params["activation"],
        "solver": "adam",
        "alpha": params["alpha"],
        "batch_size": params["batch_size"],
        "learning_rate_init": params["learning_rate_init"],
        "early_stopping": True,
        "validation_fraction": params["validation_fraction"],
        "n_iter_no_change": params["n_iter_no_change"],
        "max_iter": 500 if task_type == "classification" else 1000,
        "random_state": seed,
    }

    if task_type == "classification":
        steps = [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]

        if pca_dim > 0:
            steps.append(("pca", PCA(n_components=pca_dim, random_state=seed)))

        steps.append(("mlp", MLPClassifier(**common_mlp_params)))
        return Pipeline(steps)

    if task_type == "regression":
        regressor = Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPRegressor(**common_mlp_params)),
        ])
        estimator = TransformedTargetRegressor(
            regressor=regressor,
            transformer=StandardScaler(),
        )

        steps = [("imputer", SimpleImputer(strategy="median"))]
        if pca_dim > 0:
            steps.extend([
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=pca_dim, random_state=seed)),
            ])
            # The feature scaling is already done before PCA in this branch.
            estimator.regressor = Pipeline([
                ("mlp", MLPRegressor(**common_mlp_params)),
            ])

        steps.append(("target_regressor", estimator))
        return Pipeline(steps)

    raise ValueError("task_type должен быть 'classification' или 'regression'")


def optimize_mlp_optuna(
    X_train,
    y_train,
    train_clips,
    X_test,
    y_test,
    test_accuracy_fn,
    task_type="classification",
    experiment_name="exp_1",
    n_trials=50,
    validation_size=0.2,
    random_state=42,
    pca_dim=0,
    output_dir="optuna_mlp",
):
    """Tune MLP with Optuna, collect Accuracy metrics, and evaluate on test.

    Parameters
    ----------
    train_clips:
        The ``valid_clips`` list returned by ``calc_features`` for the training
        split. Its order must exactly match rows in X_train and y_train. It is
        used to construct an Accuracy/AccuracyRegression instance for the
        internal validation split.
    test_accuracy_fn:
        The existing Accuracy(test_data, experiment_name) or
        AccuracyRegression(test_data) instance. It is used only once, after
        tuning, for final evaluation on the untouched test split.

    Returns
    -------
    best_model, test_predictions, study, test_metrics
    """
    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)

    if task_type == "classification":
        y_train = np.asarray(y_train).reshape(-1).astype(int)
        y_test = np.asarray(y_test).reshape(-1).astype(int)
    elif task_type == "regression":
        y_train = np.asarray(y_train, dtype=np.float32).reshape(-1, 2)
        y_test = np.asarray(y_test, dtype=np.float32).reshape(-1, 2)
    else:
        raise ValueError("task_type должен быть 'classification' или 'regression'")

    if len(X_train) != len(y_train) or len(train_clips) != len(X_train):
        raise ValueError(
            "X_train, y_train и train_clips должны иметь одинаковую длину "
            "и соответствовать друг другу по порядку."
        )
    if len(X_test) != len(y_test):
        raise ValueError("X_test и y_test должны иметь одинаковую длину")
    if test_accuracy_fn is None:
        raise ValueError("test_accuracy_fn не должен быть None")

    X_train[~np.isfinite(X_train)] = np.nan
    X_test[~np.isfinite(X_test)] = np.nan

    # Reserve a part of TRAIN only for Optuna. The original test split is not
    # involved in objective calculation or parameter selection.
    indices = np.arange(len(X_train))
    stratify = None

    if task_type == "classification":
        class_labels, class_counts = np.unique(y_train, return_counts=True)
        n_val = int(np.ceil(len(y_train) * validation_size))
        n_fit = len(y_train) - n_val
        can_stratify = (
            len(class_labels) > 1
            and np.min(class_counts) >= 2
            and n_val >= len(class_labels)
            and n_fit >= len(class_labels)
        )
        if can_stratify:
            stratify = y_train
        else:
            print(
                "Предупреждение: стратифицированное разбиение невозможно; "
                "внутренняя validation-выборка будет сформирована без stratify."
            )

    fit_idx, val_idx = train_test_split(
        indices,
        test_size=validation_size,
        random_state=random_state,
        stratify=stratify,
    )

    X_fit, X_val = X_train[fit_idx], X_train[val_idx]
    y_fit, y_val = y_train[fit_idx], y_train[val_idx]
    val_clips = [train_clips[int(i)] for i in val_idx]

    if task_type == "classification":
        val_accuracy_fn = Accuracy(val_clips, experiment_name)
        objective_metric_name = "macro_f1"
    else:
        val_accuracy_fn = AccuracyRegression(val_clips)
        objective_metric_name = "mean_accuracy_valence_arousal"

    if pca_dim > 0:
        pca_dim = min(int(pca_dim), X_fit.shape[0] - 1, X_fit.shape[1])
        if pca_dim < 1:
            pca_dim = 0

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    def objective(trial):
        params = {
            "architecture": trial.suggest_categorical(
                "architecture", list(_MLP_ARCHITECTURES.keys())
            ),
            "activation": trial.suggest_categorical(
                "activation", ["relu", "tanh"]
            ),
            "alpha": trial.suggest_float("alpha", 1e-6, 1e-1, log=True),
            "learning_rate_init": trial.suggest_float(
                "learning_rate_init", 1e-4, 3e-3, log=True
            ),
            "batch_size": trial.suggest_categorical(
                "batch_size", [32, 64, 128, 256]
            ),
            "validation_fraction": trial.suggest_categorical(
                "validation_fraction", [0.1, 0.15, 0.2]
            ),
            "n_iter_no_change": trial.suggest_categorical(
                "n_iter_no_change", [20, 30, 40]
            ),
        }

        model = _build_mlp_pipeline(
            params,
            task_type=task_type,
            seed=random_state,
            pca_dim=pca_dim,
        )
        model.fit(X_fit, y_fit)
        val_pred = model.predict(X_val)

        if task_type == "classification":
            accuracy_metrics = val_accuracy_fn.calculate_metrics(y_val, val_pred)
            if "macro_f1" not in accuracy_metrics:
                raise KeyError(
                    "Accuracy.calculate_metrics() не вернул ключ 'macro_f1'. "
                    f"Получены ключи: {list(accuracy_metrics.keys())}"
                )
            score = float(accuracy_metrics["macro_f1"])
        else:
            accuracy_metrics = val_accuracy_fn.by_clips(y_val, val_pred)
            score_values = [
                accuracy_metrics[emotion]["accuracy"]
                for emotion in ("Valence", "Arousal")
            ]
            score = float(np.mean(score_values))

        # Store every scalar returned by Accuracy in Optuna's trial metadata.
        trial.set_user_attr(
            "accuracy_metrics",
            _flatten_metrics(accuracy_metrics),
        )
        return score

    study = optuna.create_study(
        direction="maximize",
        sampler=TPESampler(seed=random_state),
        study_name=f"mlp_{task_type}",
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    # Save all trial parameters, objective values, and Accuracy metrics.
    trial_rows = []
    for trial in study.trials:
        row = {
            "trial": trial.number,
            "state": trial.state.name,
            "objective_value": trial.value,
        }
        row.update({f"param_{k}": v for k, v in trial.params.items()})
        row.update({
            f"validation_{k}": v
            for k, v in trial.user_attrs.get("accuracy_metrics", {}).items()
        })
        trial_rows.append(row)

    trials_df = pd.DataFrame(trial_rows)
    trials_df.to_csv(output_path / "optuna_trials_metrics.csv", index=False)

    with open(output_path / "best_params.json", "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(study.best_params), f, ensure_ascii=False, indent=2)

    # Refit the best configuration on the complete training split.
    best_model = _build_mlp_pipeline(
        study.best_params,
        task_type=task_type,
        seed=random_state,
        pca_dim=pca_dim,
    )
    best_model.fit(X_train, y_train)
    test_predictions = best_model.predict(X_test)

    # The supplied Accuracy instance corresponds to the untouched test clips.
    if task_type == "classification":
        test_metrics = test_accuracy_fn.calculate_metrics(y_test, test_predictions)
    else:
        test_metrics = test_accuracy_fn.by_clips(y_test, test_predictions)

    with open(output_path / "best_test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(test_metrics), f, ensure_ascii=False, indent=2)

    test_metrics_flat = _flatten_metrics(test_metrics)
    pd.DataFrame(
        [{"metric": key, "value": value} for key, value in test_metrics_flat.items()]
    ).to_csv(output_path / "best_test_metrics.csv", index=False)

    joblib.dump(best_model, output_path / "best_mlp_model.joblib")

    print("\nЛучшие параметры Optuna:")
    print(study.best_params)
    print(f"Лучшая validation-метрика ({objective_metric_name}): {study.best_value:.4f}")
    print("\nМетрики Accuracy на независимой тестовой выборке:")
    print(test_metrics)
    print(f"\nРезультаты сохранены в: {output_path.resolve()}")

    return best_model, test_predictions, study, test_metrics


# ---------------------------------------------------------------------------
# Example call inside the existing __main__ block (after data/cache loading):
#
# best_model, best_pred, study, test_metrics = optimize_mlp_optuna(
#     X_train=train_feat,
#     y_train=train_y,
#     train_clips=train_data,       # valid_clips returned by calc_features
#     X_test=test_feat,
#     y_test=test_y,
#     test_accuracy_fn=accuracy_fn, # Accuracy(test_data, ...) or AccuracyRegression(test_data)
#     task_type=task_type,
#     experiment_name=experiment_name,
#     n_trials=50,
#     validation_size=0.2,
#     random_state=42,
#     output_dir=f"optuna_mlp_{task_type}",
# )
