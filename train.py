"""
Train all tree-based models with RandomizedSearchCV (TimeSeriesSplit),
refit on train+validation, evaluate test, overfitting diagnostics, plots.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import (
    RandomizedSearchCV,
    TimeSeriesSplit,
    learning_curve,
)

from config import CV_SPLITS, N_ITER_SEARCH, N_JOBS, OUTPUT_DIR, RANDOM_STATE
from features import load_dataset
from models import get_model_search_spaces


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _metrics_row(name: str, y_train, p_train, y_val, p_val, y_test, p_test) -> Dict[str, Any]:
    return {
        "model": name,
        "train_mae": mean_absolute_error(y_train, p_train),
        "val_mae": mean_absolute_error(y_val, p_val),
        "test_mae": mean_absolute_error(y_test, p_test),
        "train_rmse": _rmse(y_train, p_train),
        "val_rmse": _rmse(y_val, p_val),
        "test_rmse": _rmse(y_test, p_test),
    }


def _refit_with_optional_early_stopping(
    model: Any,
    X_tv: np.ndarray,
    y_tv: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    model_name: str,
) -> Any:
    m = clone(model)
    if model_name == "XGBoost":
        m.set_params(early_stopping_rounds=40)
        m.fit(X_tv, y_tv, eval_set=[(X_val, y_val)], verbose=False)
    elif model_name == "LightGBM":
        try:
            from lightgbm import early_stopping, log_evaluation

            callbacks = [early_stopping(stopping_rounds=40, verbose=False), log_evaluation(period=0)]
            m.fit(X_tv, y_tv, eval_set=[(X_val, y_val)], callbacks=callbacks)
        except TypeError:
            m.fit(
                X_tv,
                y_tv,
                eval_set=[(X_val, y_val)],
                callbacks=[early_stopping(stopping_rounds=40, verbose=False)],
            )
    else:
        m.fit(X_tv, y_tv)
    return m


def run_search(
    name: str,
    estimator: Any,
    param_dist: Dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> RandomizedSearchCV:
    tscv = TimeSeriesSplit(n_splits=CV_SPLITS)
    search = RandomizedSearchCV(
        estimator=clone(estimator),
        param_distributions=param_dist,
        n_iter=N_ITER_SEARCH,
        scoring="neg_mean_absolute_error",
        cv=tscv,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
        refit=True,
        verbose=0,
    )
    search.fit(X_train, y_train)
    return search


def _estimator_for_learning_curve(name: str, estimator: Any) -> Any:
    """learning_curve calls fit(X,y) only; strip early stopping that requires eval_set."""
    e = clone(estimator)
    if name == "XGBoost":
        e.set_params(early_stopping_rounds=None)
    return e


def plot_learning_curve(
    name: str,
    estimator: Any,
    X: np.ndarray,
    y: np.ndarray,
    out_path: Path,
) -> None:
    tscv = TimeSeriesSplit(n_splits=min(CV_SPLITS, 4))
    train_sizes, train_scores, val_scores = learning_curve(
        _estimator_for_learning_curve(name, estimator),
        X,
        y,
        train_sizes=np.linspace(0.2, 1.0, 6),
        cv=tscv,
        scoring="neg_mean_absolute_error",
        n_jobs=N_JOBS,
        shuffle=False,
    )
    train_mae = -train_scores.mean(axis=1)
    val_mae = -val_scores.mean(axis=1)
    plt.figure(figsize=(8, 5))
    plt.plot(train_sizes, train_mae, "o-", label="train MAE (CV)")
    plt.plot(train_sizes, val_mae, "o-", label="validation MAE (CV)")
    plt.xlabel("Training examples")
    plt.ylabel("MAE (lower is better)")
    plt.title(f"Learning curve — {name}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def plot_complexity_decision_tree(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    out_path: Path,
) -> None:
    from sklearn.tree import DecisionTreeRegressor

    depths = np.arange(2, 25, 2)
    tr, va = [], []
    for d in depths:
        dt = DecisionTreeRegressor(max_depth=int(d), random_state=RANDOM_STATE)
        dt.fit(X_train, y_train)
        tr.append(mean_absolute_error(y_train, dt.predict(X_train)))
        va.append(mean_absolute_error(y_val, dt.predict(X_val)))
    plt.figure(figsize=(8, 5))
    plt.plot(depths, tr, "o-", label="train MAE")
    plt.plot(depths, va, "o-", label="val MAE")
    plt.xlabel("max_depth")
    plt.ylabel("MAE")
    plt.title("DecisionTree complexity curve (fixed defaults otherwise)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    X, y, train_idx, val_idx, test_idx = load_dataset()
    X_np = X.to_numpy()
    y_np = y.to_numpy()

    Xi_train, yi_train = X_np[train_idx], y_np[train_idx]
    Xi_val, yi_val = X_np[val_idx], y_np[val_idx]
    Xi_test, yi_test = X_np[test_idx], y_np[test_idx]

    tv_idx = np.concatenate([train_idx, val_idx])
    Xi_tv, yi_tv = X_np[tv_idx], y_np[tv_idx]

    spaces = get_model_search_spaces()
    results_rows: List[Dict[str, Any]] = []
    search_details: List[Dict[str, Any]] = []
    refitted: Dict[str, Any] = {}

    for name, (base_est, param_dist) in spaces.items():
        search = run_search(name, base_est, param_dist, Xi_train, yi_train)
        best = search.best_estimator_
        search_details.append(
            {
                "model": name,
                "best_params": search.best_params_,
                "best_cv_mae": float(-search.best_score_),
            }
        )

        final_model = _refit_with_optional_early_stopping(
            best, Xi_tv, yi_tv, Xi_val, yi_val, name
        )
        refitted[name] = final_model

        p_tr = final_model.predict(Xi_train)
        p_va = final_model.predict(Xi_val)
        p_te = final_model.predict(Xi_test)
        results_rows.append(_metrics_row(name, yi_train, p_tr, yi_val, p_va, yi_test, p_te))

    metrics_df = pd.DataFrame(results_rows)
    print("\n=== Train / Val / Test metrics (refit on train+val) ===")
    print(metrics_df.to_string(index=False))

    with open(OUTPUT_DIR / "search_best.json", "w", encoding="utf-8") as f:
        json.dump(search_details, f, indent=2)
    metrics_df.to_csv(OUTPUT_DIR / "metrics_train_val_test.csv", index=False)

    # Learning curves for two best models by test MAE
    ranked = metrics_df.sort_values("test_mae")
    top_two = ranked["model"].head(2).tolist()
    for mname in top_two:
        plot_learning_curve(
            mname,
            refitted[mname],
            Xi_tv,
            yi_tv,
            OUTPUT_DIR / f"learning_curve_{mname.replace(' ', '_')}.png",
        )

    plot_complexity_decision_tree(
        Xi_train, yi_train, Xi_val, yi_val, OUTPUT_DIR / "complexity_decision_tree_depth.png"
    )

    # Train vs val MAE gap (overfitting signal)
    metrics_df["mae_gap_train_val"] = metrics_df["train_mae"] - metrics_df["val_mae"]
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(metrics_df))
    w = 0.35
    ax.bar(x - w / 2, metrics_df["train_mae"], width=w, label="train MAE")
    ax.bar(x + w / 2, metrics_df["val_mae"], width=w, label="val MAE")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_df["model"], rotation=15, ha="right")
    ax.set_ylabel("MAE")
    ax.set_title("Train vs validation MAE (large train advantage suggests overfit)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "train_val_mae_gap.png", dpi=120)
    plt.close()

    print(f"\nArtifacts written to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
