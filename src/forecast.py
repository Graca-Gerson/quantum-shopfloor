"""Lead-time forecast and delay risk, using only what is known when an order is released.

Honesty rules enforced here (and tested):

* Features come only from release-time fields; any post-release column raises an error.
* The split is temporal: train on the past, validate next, test on the future, with no
  release date shared between parts.
* A training label is used only if the order was already finished before validation
  starts (an order released in the past but still open has no known lead time yet). The
  same rule applies to the validation labels used for model choice and residuals.
* The model is chosen by validation MAE; the test split is only for reporting.
* Delay risk comes from the empirical distribution of validation residuals.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src import data

SEED = data.SEED
TRAIN_SHARE = 0.60
VALIDATION_SHARE = 0.20  # the remaining 20 % is the test split

NUMERIC_FEATURES = [
    "quantity",
    "n_operations",
    "shop_load_pct",
    "supplier_delay_days",
    "registered_lead_time_days",
    "release_month",
]
CATEGORICAL_FEATURES = ["family", "customer_tier"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

MODEL_NAMES = ("linear_regression", "gradient_boosting")
REFERENCE = "registered_lead_time"


@dataclass(frozen=True)
class Split:
    """Temporal 60 / 20 / 20 split of the order history.

    Attributes
    ----------
    train : pandas.DataFrame
        Orders released before validation starts AND finished before it starts.
    validation : pandas.DataFrame
        Every order released in the validation window.
    validation_labeled : pandas.DataFrame
        Validation orders finished before the test window starts (used for model choice and
        residuals).
    test : pandas.DataFrame
        Every order released in the test window (reporting only).
    n_released_train : int
        Orders released in the training window, finished or not.
    """

    train: pd.DataFrame  # released before validation AND finished before validation starts
    validation: pd.DataFrame  # every order released in the validation window
    validation_labeled: pd.DataFrame  # validation orders finished before the test starts
    test: pd.DataFrame
    n_released_train: int


@dataclass
class ForecastResult:
    """Fitted models, the model choice and the test metrics.

    Attributes
    ----------
    chosen_model : str
        Name of the model with the lowest validation MAE.
    validation_mae : dict of str to float
        Validation MAE of each model, in days.
    test_metrics : dict
        Test metrics of each model and of the registered lead time (the reference).
    residuals : numpy.ndarray
        Validation residuals (real minus predicted, days) of the chosen model.
    reference_residuals : numpy.ndarray
        Validation residuals of the registered lead time.
    models : dict of str to sklearn.pipeline.Pipeline
        Fitted pipelines.
    """

    chosen_model: str
    validation_mae: dict[str, float]
    test_metrics: dict[str, dict[str, float]]
    residuals: np.ndarray  # validation residuals (real - predicted) of the chosen model
    reference_residuals: np.ndarray
    models: dict[str, Pipeline] = field(repr=False)


def build_features(frame: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
    """Build the model inputs, refusing any post-release column.

    Parameters
    ----------
    frame : pandas.DataFrame
        Orders with at least the requested columns and ``release_date``.
    features : list of str, optional
        Columns to use (default ``FEATURES``).

    Returns
    -------
    pandas.DataFrame
        The feature columns, with ``release_month`` derived from the release date.

    Raises
    ------
    ValueError
        If a requested feature only exists after release (leakage guard).
    """
    features = list(FEATURES if features is None else features)
    leaky = sorted(set(features) & set(data.POST_RELEASE_COLUMNS))
    if leaky:
        raise ValueError(f"post-release columns cannot be features: {leaky}")
    source = frame.assign(release_month=pd.to_datetime(frame["release_date"]).dt.month)
    return source[features].reset_index(drop=True)


def temporal_split(frame: pd.DataFrame) -> Split:
    """Split 60 / 20 / 20 by release date, cutting only between different dates.

    Parameters
    ----------
    frame : pandas.DataFrame
        The order history.

    Returns
    -------
    Split
        Train, validation and test parts.

    Notes
    -----
    A label exists only once an order is finished. Training keeps only orders finished
    before the validation window opens, and the validation labels only orders finished before
    the test window opens, so no part learns from a future it could not have seen.
    """
    ordered = frame.sort_values(["release_date", "order_id"], kind="stable").reset_index(drop=True)
    n = len(ordered)
    validation_start = ordered["release_date"].iloc[int(TRAIN_SHARE * n)]
    test_start = ordered["release_date"].iloc[int((TRAIN_SHARE + VALIDATION_SHARE) * n)]
    released_train = ordered[ordered["release_date"] < validation_start]
    validation = ordered[(ordered["release_date"] >= validation_start) & (ordered["release_date"] < test_start)]
    test = ordered[ordered["release_date"] >= test_start]
    return Split(
        train=released_train[released_train["completion_date"] < validation_start],
        validation=validation,
        validation_labeled=validation[validation["completion_date"] < test_start],
        test=test,
        n_released_train=len(released_train),
    )


def _pipeline(regressor) -> Pipeline:
    encoder = ColumnTransformer(
        [("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES)],
        remainder="passthrough",
    )
    return Pipeline([("encode", encoder), ("model", regressor)])


def fit_models(train: pd.DataFrame) -> dict[str, Pipeline]:
    """Fit the two pre-registered models with fixed hyperparameters (no search).

    Parameters
    ----------
    train : pandas.DataFrame
        Training orders (with ``real_lead_time_days``).

    Returns
    -------
    dict of str to sklearn.pipeline.Pipeline
        ``linear_regression`` and ``gradient_boosting``, both fitted.
    """
    target = train["real_lead_time_days"].to_numpy()
    models = {
        "linear_regression": _pipeline(LinearRegression()),
        "gradient_boosting": _pipeline(HistGradientBoostingRegressor(random_state=SEED)),
    }
    for model in models.values():
        model.fit(build_features(train), target)
    return models


def predict(model: Pipeline, frame: pd.DataFrame) -> np.ndarray:
    """Predict the lead time of each order, in days.

    Parameters
    ----------
    model : sklearn.pipeline.Pipeline
        A fitted pipeline from :func:`fit_models`.
    frame : pandas.DataFrame
        Orders with the release-time columns.

    Returns
    -------
    numpy.ndarray
        Predicted lead time in days, one per order.
    """
    return model.predict(build_features(frame))


def delay_risk(
    predicted_days: np.ndarray,
    due_days: np.ndarray,
    residuals: np.ndarray,
    elapsed_days: np.ndarray | None = None,
    reduction_days: np.ndarray | None = None,
) -> np.ndarray:
    """Probability that an order finishes after its due date.

    ``P(real - reduction > due)``, with ``real = predicted + residual`` and the residual drawn
    from the empirical validation residuals.

    Parameters
    ----------
    predicted_days : numpy.ndarray
        Predicted lead time of each order, in days.
    due_days : numpy.ndarray
        Days from release to the due date.
    residuals : numpy.ndarray
        Validation residuals (real minus predicted, days) of the model.
    elapsed_days : numpy.ndarray, optional
        Days since release on the plan date. If given, the order is known to be still open,
        so the probability is conditioned on ``real > elapsed``.
    reduction_days : numpy.ndarray, optional
        Lead-time reduction bought with overtime, in days (default none).

    Returns
    -------
    numpy.ndarray
        Delay risk in ``[0, 1]`` for each order.

    Notes
    -----
    Empirical residuals instead of a normal error: the simulated lead times are skewed
    (congestion only adds time), and the residuals carry that shape into the risk.
    """
    predicted = np.asarray(predicted_days, dtype=float)
    due = np.asarray(due_days, dtype=float)
    reduction = np.zeros_like(predicted) if reduction_days is None else np.asarray(reduction_days, dtype=float)
    # One row per order, one column per residual: each cell is one plausible real lead time.
    res = np.asarray(residuals, dtype=float)[None, :]
    # Late when predicted + residual - reduction > due, rearranged to compare residuals only.
    late = res > (due + reduction - predicted)[:, None]
    if elapsed_days is None:
        return late.mean(axis=1)
    # Conditioning on "still open": keep only the residuals for which the order would not have
    # finished yet, then take the late share among them (P(late | open) = P(late and open) / P(open)).
    open_now = res > (np.asarray(elapsed_days, dtype=float) - predicted)[:, None]
    counts = open_now.sum(axis=1)
    # If no residual is compatible with "still open", the order is certainly running late.
    return np.where(counts > 0, (late & open_now).sum(axis=1) / np.maximum(counts, 1), 1.0)


def _metrics(predicted: np.ndarray, frame: pd.DataFrame, residuals: np.ndarray) -> dict[str, float]:
    real = frame["real_lead_time_days"].to_numpy()
    due = frame["due_days"].to_numpy()
    actual_late = frame["late"].to_numpy()
    predicted_late = predicted > due
    risk = delay_risk(predicted, due, residuals)
    return {
        "mae_days": float(np.mean(np.abs(predicted - real))),
        "mape_pct": float(100.0 * np.mean(np.abs(predicted - real) / real)),
        "balanced_accuracy_late": float(balanced_accuracy_score(actual_late, predicted_late)),
        "recall_late": float(recall_score(actual_late, predicted_late)),
        "brier_risk": float(np.mean((risk - actual_late) ** 2)),
    }


def run(split: Split) -> ForecastResult:
    """Fit both models, choose by validation MAE, and report on the test split.

    Parameters
    ----------
    split : Split
        Output of :func:`temporal_split`.

    Returns
    -------
    ForecastResult
        Models, the choice, validation MAE, test metrics and residuals.
    """
    models = fit_models(split.train)
    val = split.validation_labeled
    val_real = val["real_lead_time_days"].to_numpy()
    val_pred = {name: predict(model, val) for name, model in models.items()}
    validation_mae = {name: float(np.mean(np.abs(pred - val_real))) for name, pred in val_pred.items()}
    chosen = min(validation_mae, key=validation_mae.get)

    reference_val = val["registered_lead_time_days"].to_numpy(dtype=float)
    reference_residuals = val_real - reference_val
    test_metrics = {
        REFERENCE: _metrics(
            split.test["registered_lead_time_days"].to_numpy(dtype=float), split.test, reference_residuals
        )
    }
    for name, model in models.items():
        test_metrics[name] = _metrics(predict(model, split.test), split.test, val_real - val_pred[name])

    return ForecastResult(
        chosen_model=chosen,
        validation_mae=validation_mae,
        test_metrics=test_metrics,
        residuals=val_real - val_pred[chosen],
        reference_residuals=reference_residuals,
        models=models,
    )


# --- Pre-registered verdict and saved results -------------------------------------------------

RESULTS_PATH = "results/forecast_metrics.json"
# Thresholds from docs/experiment_plan.md, section 4 (forecast).
SUCCESS_MAE_RATIO = 0.70
FAILURE_MAE_RATIO = 0.90
SUCCESS_BA_GAIN = 0.10
_EPS = 1e-12  # guards threshold comparisons against floating-point representation (0.6 - 0.5 != 0.1)


def verdict(test_metrics: dict[str, dict[str, float]], chosen_model: str) -> str:
    """Pre-registered forecast verdict.

    Parameters
    ----------
    test_metrics : dict
        Test metrics per model, including the reference ``REFERENCE``.
    chosen_model : str
        The model chosen on validation.

    Returns
    -------
    str
        ``"success"``, ``"partial_success"`` or ``"failure"``. Failure: MAE above 90 % of the
        reference, or no balanced-accuracy gain. Success: MAE at most 70 % of the reference, a
        gain of at least 0.10 and a lower Brier score. Anything else is partial success
        (interpretation logged in the experiment plan's change log).
    """
    ref = test_metrics[REFERENCE]
    model = test_metrics[chosen_model]
    mae_ratio = model["mae_days"] / ref["mae_days"]
    ba_gain = model["balanced_accuracy_late"] - ref["balanced_accuracy_late"]
    if mae_ratio > FAILURE_MAE_RATIO + _EPS or ba_gain <= _EPS:
        return "failure"
    if (
        mae_ratio <= SUCCESS_MAE_RATIO + _EPS
        and ba_gain >= SUCCESS_BA_GAIN - _EPS
        and model["brier_risk"] < ref["brier_risk"]
    ):
        return "success"
    return "partial_success"


def results_dict(result: ForecastResult) -> dict:
    """Summarize a forecast run for the results file.

    Parameters
    ----------
    result : ForecastResult
        Output of :func:`run`.

    Returns
    -------
    dict
        Chosen model, validation MAE, test metrics, ratios against the reference and verdict.
    """
    ref = result.test_metrics[REFERENCE]
    chosen = result.test_metrics[result.chosen_model]
    return {
        "chosen_model": result.chosen_model,
        "validation_mae": result.validation_mae,
        "test_metrics": result.test_metrics,
        "mae_ratio_vs_registered": chosen["mae_days"] / ref["mae_days"],
        "balanced_accuracy_gain_vs_registered": chosen["balanced_accuracy_late"] - ref["balanced_accuracy_late"],
        "verdict": verdict(result.test_metrics, result.chosen_model),
    }


def save_results(result: ForecastResult, path: str = RESULTS_PATH) -> dict:
    """Write :func:`results_dict` as sorted JSON with LF line endings.

    Parameters
    ----------
    result : ForecastResult
        Output of :func:`run`.
    path : str, optional
        Destination (default ``results/forecast_metrics.json``).

    Returns
    -------
    dict
        The saved payload.
    """
    import json

    payload = results_dict(result)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return payload


def load_results(path: str | None = None) -> dict:
    """Read the saved forecast results.

    Parameters
    ----------
    path : str, optional
        File to read (default: the versioned results file).

    Returns
    -------
    dict
        The saved payload.
    """
    import json
    from pathlib import Path

    target = Path(path) if path else Path(__file__).resolve().parents[1] / RESULTS_PATH
    return json.loads(target.read_text(encoding="utf-8"))


if __name__ == "__main__":
    summary = save_results(run(temporal_split(data.generate_orders())))
    print(f"chosen model: {summary['chosen_model']} | verdict: {summary['verdict']}")
