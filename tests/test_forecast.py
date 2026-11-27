"""Tests for the lead-time forecast (src/forecast.py): no leakage, honest split, risk method."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import data, forecast


@pytest.fixture(scope="module")
def orders() -> pd.DataFrame:
    return data.generate_orders()


@pytest.fixture(scope="module")
def split(orders: pd.DataFrame) -> forecast.Split:
    return forecast.temporal_split(orders)


@pytest.fixture(scope="module")
def result(split: forecast.Split) -> forecast.ForecastResult:
    return forecast.run(split)


# --- Leakage -----------------------------------------------------------------------------


def test_features_never_include_post_release_fields() -> None:
    forbidden = set(data.POST_RELEASE_COLUMNS) | {"due_date", "order_id"}
    assert forbidden.isdisjoint(forecast.FEATURES)
    assert forbidden.isdisjoint(forecast.NUMERIC_FEATURES + forecast.CATEGORICAL_FEATURES)


def test_build_features_ignores_post_release_values(orders: pd.DataFrame) -> None:
    tampered = orders.copy()
    rng = np.random.default_rng(0)
    tampered["real_lead_time_days"] = rng.permutation(tampered["real_lead_time_days"].to_numpy())
    tampered["actual_delay_days"] = 999.0
    tampered["late"] = ~tampered["late"]
    tampered["completion_date"] = "2099-01-01"
    pd.testing.assert_frame_equal(forecast.build_features(orders), forecast.build_features(tampered))


def test_build_features_refuses_a_leaky_feature_list(orders: pd.DataFrame) -> None:
    for leaky in data.POST_RELEASE_COLUMNS:
        with pytest.raises(ValueError, match="post-release"):
            forecast.build_features(orders, features=forecast.FEATURES + [leaky])


def test_fitted_models_do_not_read_post_release_columns(split: forecast.Split) -> None:
    models = forecast.fit_models(split.train)
    test = split.test
    tampered = test.copy()
    for column in data.POST_RELEASE_COLUMNS:
        tampered[column] = tampered[column].sample(frac=1.0, random_state=1).to_numpy()
    for name, model in models.items():
        np.testing.assert_array_equal(forecast.predict(model, test), forecast.predict(model, tampered), err_msg=name)


# --- Temporal split ------------------------------------------------------------------------


def test_split_is_temporal_without_shared_dates(split: forecast.Split) -> None:
    assert split.train["release_date"].max() < split.validation["release_date"].min()
    assert split.validation["release_date"].max() < split.test["release_date"].min()


def test_split_sizes_follow_the_plan(orders: pd.DataFrame, split: forecast.Split) -> None:
    n = len(orders)
    assert abs(split.n_released_train / n - 0.60) < 0.02
    assert abs(len(split.validation) / n - 0.20) < 0.02
    assert abs(len(split.test) / n - 0.20) < 0.02


def test_training_labels_were_known_before_validation_starts(split: forecast.Split) -> None:
    assert split.train["completion_date"].max() < split.validation["release_date"].min()


def test_validation_labels_were_known_before_test_starts(split: forecast.Split) -> None:
    assert split.validation_labeled["completion_date"].max() < split.test["release_date"].min()


# --- Delay risk ----------------------------------------------------------------------------


def test_risk_matches_hand_computed_example() -> None:
    residuals = np.array([-1.0, 0.0, 1.0, 2.0])
    risk = forecast.delay_risk(np.array([10.0]), np.array([10.0]), residuals)
    assert risk[0] == pytest.approx(0.5)  # P(residual > 0) = 2/4


def test_risk_falls_with_more_slack_and_with_overtime() -> None:
    residuals = np.linspace(-3, 5, 81)
    pred = np.array([10.0, 10.0, 10.0])
    due = np.array([9.0, 11.0, 13.0])
    risk = forecast.delay_risk(pred, due, residuals)
    assert risk[0] > risk[1] > risk[2]
    helped = forecast.delay_risk(pred, due, residuals, reduction_days=np.array([1.0, 1.0, 1.0]))
    assert (helped <= risk).all() and (helped < risk).any()


def test_risk_is_a_probability() -> None:
    residuals = np.linspace(-3, 5, 81)
    risk = forecast.delay_risk(np.array([5.0, 50.0]), np.array([30.0, 1.0]), residuals)
    assert ((risk >= 0) & (risk <= 1)).all()
    assert risk[0] == 0.0 and risk[1] == 1.0


def test_risk_conditions_on_order_still_open() -> None:
    residuals = np.array([-2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    pred, due = np.array([10.0]), np.array([11.0])
    fresh = forecast.delay_risk(pred, due, residuals)
    # 10 days already elapsed and still open: residual must exceed 0, so only {1, 2, 3} remain.
    still_open = forecast.delay_risk(pred, due, residuals, elapsed_days=np.array([10.0]))
    assert fresh[0] == pytest.approx(2 / 6)
    assert still_open[0] == pytest.approx(2 / 3)


# --- Pipeline ------------------------------------------------------------------------------


def test_model_choice_uses_validation_not_test(result: forecast.ForecastResult) -> None:
    by_validation = min(result.validation_mae, key=result.validation_mae.get)
    assert result.chosen_model == by_validation


def test_metrics_report_every_model_and_the_reference(result: forecast.ForecastResult) -> None:
    assert set(result.test_metrics) == {"registered_lead_time", "linear_regression", "gradient_boosting"}
    for metrics in result.test_metrics.values():
        assert {"mae_days", "mape_pct", "balanced_accuracy_late", "recall_late", "brier_risk"} <= set(metrics)


# --- Saved results ---------------------------------------------------------------------------

# Tolerance for numbers that may differ across operating systems: gradient boosting relies
# on floating-point sums whose order can change with the CPU and the BLAS build. 1 % relative
# (or 0.005 absolute for values near zero) is far below any difference the README discusses.
REL_TOL, ABS_TOL = 0.01, 0.005


def test_saved_results_match_the_pipeline(result: forecast.ForecastResult) -> None:
    saved = forecast.load_results()
    fresh = forecast.results_dict(result)
    assert saved["chosen_model"] == fresh["chosen_model"]
    for name, metrics in fresh["test_metrics"].items():
        for key, value in metrics.items():
            assert saved["test_metrics"][name][key] == pytest.approx(value, rel=REL_TOL, abs=ABS_TOL), (name, key)
    for name, value in fresh["validation_mae"].items():
        assert saved["validation_mae"][name] == pytest.approx(value, rel=REL_TOL, abs=ABS_TOL), name


def test_saved_results_record_the_pre_registered_verdict() -> None:
    saved = forecast.load_results()
    assert saved["verdict"] in {"success", "partial_success", "failure"}
    assert saved["verdict"] == forecast.verdict(saved["test_metrics"], saved["chosen_model"])


def test_verdict_thresholds_follow_the_experiment_plan() -> None:
    def metrics(mae: float, ba: float, brier: float) -> dict[str, float]:
        return {"mae_days": mae, "balanced_accuracy_late": ba, "brier_risk": brier}

    ref = metrics(2.0, 0.5, 0.2)
    assert forecast.verdict({"registered_lead_time": ref, "m": metrics(1.4, 0.6, 0.1)}, "m") == "success"
    assert forecast.verdict({"registered_lead_time": ref, "m": metrics(1.41, 0.6, 0.1)}, "m") == "partial_success"
    assert forecast.verdict({"registered_lead_time": ref, "m": metrics(1.4, 0.59, 0.1)}, "m") == "partial_success"
    assert forecast.verdict({"registered_lead_time": ref, "m": metrics(1.81, 0.6, 0.1)}, "m") == "failure"
    assert forecast.verdict({"registered_lead_time": ref, "m": metrics(1.4, 0.5, 0.1)}, "m") == "failure"
    # Worse Brier score with everything else at success level is only a partial success.
    assert forecast.verdict({"registered_lead_time": ref, "m": metrics(1.4, 0.6, 0.3)}, "m") == "partial_success"


def test_risk_is_certain_when_no_residual_fits_an_order_still_open() -> None:
    residuals = np.array([-1.0, 0.0, 1.0])
    # Predicted 10 days, 20 already elapsed and still open: no residual explains it -> certainly late.
    risk = forecast.delay_risk(np.array([10.0]), np.array([30.0]), residuals, elapsed_days=np.array([20.0]))
    assert risk[0] == 1.0
