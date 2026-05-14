"""Model constructors and hyperparameter search spaces for RandomizedSearchCV."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import randint, uniform

from sklearn.ensemble import AdaBoostRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

from config import RANDOM_STATE

try:
    import xgboost as xgb
except ImportError:  # pragma: no cover
    xgb = None

try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover
    lgb = None


def _require_xgb():
    if xgb is None:
        raise ImportError("xgboost is required. pip install xgboost")


def _require_lgb():
    if lgb is None:
        raise ImportError("lightgbm is required. pip install lightgbm")


def get_model_search_spaces() -> Dict[str, Tuple[Any, Dict[str, Any]]]:
    """
    Each value is (estimator, param_distributions) for RandomizedSearchCV.
    Distributions use scipy.stats objects or lists as sklearn expects.
    """
    _require_xgb()
    _require_lgb()

    dt = DecisionTreeRegressor(random_state=RANDOM_STATE)
    dt_space: Dict[str, Any] = {
        "max_depth": randint(2, 25),
        "min_samples_leaf": randint(1, 50),
        "min_samples_split": randint(2, 40),
        "max_features": uniform(0.3, 0.7),
    }

    rf = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)
    rf_space: Dict[str, Any] = {
        "n_estimators": randint(50, 400),
        "max_depth": randint(4, 30),
        "min_samples_leaf": randint(1, 20),
        "max_features": uniform(0.3, 0.7),
    }

    ada = AdaBoostRegressor(
        estimator=DecisionTreeRegressor(random_state=RANDOM_STATE),
        random_state=RANDOM_STATE,
    )
    ada_space: Dict[str, Any] = {
        "n_estimators": randint(50, 300),
        "learning_rate": uniform(0.01, 0.5),
        "estimator__max_depth": randint(1, 8),
        "estimator__min_samples_leaf": randint(1, 15),
    }

    xgb_est = xgb.XGBRegressor(
        objective="reg:squarederror",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist",
    )
    xgb_space: Dict[str, Any] = {
        "n_estimators": randint(100, 600),
        "max_depth": randint(2, 12),
        "learning_rate": uniform(0.01, 0.2),
        "subsample": uniform(0.6, 0.35),
        "colsample_bytree": uniform(0.6, 0.35),
        "reg_alpha": uniform(0.0, 2.0),
        "reg_lambda": uniform(0.5, 3.0),
    }

    lgb_est = lgb.LGBMRegressor(
        objective="regression",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=-1,
    )
    lgb_space: Dict[str, Any] = {
        "n_estimators": randint(100, 600),
        "num_leaves": randint(16, 128),
        "learning_rate": uniform(0.01, 0.2),
        "subsample": uniform(0.6, 0.35),
        "colsample_bytree": uniform(0.6, 0.35),
        "reg_alpha": uniform(0.0, 2.0),
        "reg_lambda": uniform(0.5, 3.0),
        "min_child_samples": randint(5, 80),
    }

    return {
        "DecisionTree": (dt, dt_space),
        "RandomForest": (rf, rf_space),
        "AdaBoost": (ada, ada_space),
        "XGBoost": (xgb_est, xgb_space),
        "LightGBM": (lgb_est, lgb_space),
    }
