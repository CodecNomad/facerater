from __future__ import annotations

import pytest

from facerater.appearance import (
    AppearancePrediction,
    aggregate_appearance_predictions,
)


def _predictions() -> list[AppearancePrediction]:
    return [
        AppearancePrediction(
            model_id="fbp_medium_scut",
            model_version="1",
            raw_score=2.96974,
            raw_scale=(1.0, 5.0),
            group="medium",
            dataset="scut",
        ),
        AppearancePrediction(
            model_id="fbp_medium_meb",
            model_version="1",
            raw_score=4.7692,
            raw_scale=(1.0, 10.0),
            group="medium",
            dataset="meb",
        ),
        AppearancePrediction(
            model_id="fbp_pro_scut",
            model_version="1",
            raw_score=3.33506,
            raw_scale=(1.0, 5.0),
            group="pro",
            dataset="scut",
        ),
        AppearancePrediction(
            model_id="fbp_pro_meb",
            model_version="1",
            raw_score=5.21581,
            raw_scale=(1.0, 10.0),
            group="pro",
            dataset="meb",
        ),
    ]


def test_aggregate_pairs_scales_into_headline() -> None:
    headline = aggregate_appearance_predictions(_predictions())
    assert headline is not None
    assert headline.percentile == pytest.approx(48, abs=3)
    assert headline.score == pytest.approx(headline.percentile / 10.0)
    assert headline.score_max == 10.0
    assert len(headline.components) == 2
    payload = headline.to_dict()
    assert payload["source"] == "appearance_composite"
    assert payload["score"] == pytest.approx(headline.score, abs=1e-4)
    assert payload["score_max"] == 10.0
    assert payload["people_who_look_worse_percent"] == headline.percentile
    assert payload["people_who_look_better_percent"] == 100 - headline.percentile
    assert "estimate" not in payload
    assert "half_point_estimate" not in payload
    assert "raw_estimate" not in payload
    assert "confidence" not in payload
    assert "score_range" not in payload


def test_aggregate_groups_single_scale_with_normalized_weight() -> None:
    scut_only = AppearancePrediction(
        model_id="fbp_pro_scut",
        model_version="1",
        raw_score=3.33506,
        raw_scale=(1.0, 5.0),
        group="pro",
        dataset="scut",
    )
    headline = aggregate_appearance_predictions([scut_only])
    assert headline is not None
    assert headline.components[0]["z_score"] == pytest.approx(0.93437, abs=1e-3)
    assert headline.score == pytest.approx(headline.percentile / 10.0)


def test_score_is_fractional_not_rounded() -> None:
    prediction = AppearancePrediction(
        model_id="fbp_pro_scut",
        model_version="1",
        raw_score=3.1168,
        raw_scale=(1.0, 5.0),
        group="pro",
        dataset="scut",
    )
    headline = aggregate_appearance_predictions([prediction])
    assert headline is not None
    assert headline.percentile == 64
    assert headline.score == pytest.approx(6.4)


def test_aggregate_score_spans_zero_to_ten() -> None:
    high = AppearancePrediction(
        model_id="fbp_pro_scut",
        model_version="1",
        raw_score=5.0,
        raw_scale=(1.0, 5.0),
        group="pro",
        dataset="scut",
    )
    low = AppearancePrediction(
        model_id="fbp_pro_scut",
        model_version="1",
        raw_score=1.0,
        raw_scale=(1.0, 5.0),
        group="pro",
        dataset="scut",
    )
    high_headline = aggregate_appearance_predictions([high])
    low_headline = aggregate_appearance_predictions([low])
    assert high_headline is not None and low_headline is not None
    assert high_headline.score == 10.0
    assert low_headline.score == 0.0


def test_aggregate_ignores_unrecognized_predictions() -> None:
    prediction = AppearancePrediction(
        model_id="unknown",
        model_version="1",
        raw_score=5.0,
        raw_scale=(0.0, 100.0),
    )
    assert aggregate_appearance_predictions([prediction]) is None
    assert aggregate_appearance_predictions([]) is None


def test_aggregate_uses_all_five_backbones() -> None:
    predictions = list(_predictions())
    for group in ("compact_rn18", "nano_mnv3s", "small_mnv4s"):
        predictions.extend(
            [
                AppearancePrediction(
                    model_id=f"fbp_{group}_scut",
                    model_version="1",
                    raw_score=2.98,
                    raw_scale=(1.0, 5.0),
                    group=group,
                    dataset="scut",
                ),
                AppearancePrediction(
                    model_id=f"fbp_{group}_meb",
                    model_version="1",
                    raw_score=5.24,
                    raw_scale=(1.0, 10.0),
                    group=group,
                    dataset="meb",
                ),
            ]
        )
    headline = aggregate_appearance_predictions(predictions)
    assert headline is not None
    assert len(headline.components) == 5
    assert 0 <= headline.percentile <= 100
