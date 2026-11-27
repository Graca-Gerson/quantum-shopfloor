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


def test_model_choice_uses_validation_not_test(split: forecast.Split) -> None:
    result = forecast.run(split)
    by_validation = min(result.validation_mae, key=result.validation_mae.get)
    assert result.chosen_model == by_validation


def test_metrics_report_every_model_and_the_reference(split: forecast.Split) -> None:
    result = forecast.run(split)
    assert set(result.test_metrics) == {"registered_lead_time", "linear_regression", "gradient_boosting"}
    for metrics in result.test_metrics.values():
        assert {"mae_days", "mape_pct", "balanced_accuracy_late", "recall_late", "brier_risk"} <= set(metrics)
