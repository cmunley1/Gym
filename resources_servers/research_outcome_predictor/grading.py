# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import json
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


Direction = Literal["increase", "decrease", "unchanged"]
Outcome = Literal["improved", "unchanged", "degraded"]
SuccessOperator = Literal[">=", "<="]


class ExperimentMetadata(BaseModel):
    model_config = ConfigDict(extra="allow")

    task_id: str
    domain: str
    primary_metric: str
    unit: str
    baseline_value: float
    expected_value: float
    higher_is_better: bool
    success_threshold: float
    success_operator: SuccessOperator
    relative_tolerance: float = Field(default=0.1, gt=0)
    direction_tolerance: float = Field(default=0.02, ge=0)


class OutcomePrediction(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore")

    metric_value: float | int = Field(allow_inf_nan=False)
    direction: Direction
    outcome: Outcome
    success_probability: float | int = Field(ge=0, le=1, allow_inf_nan=False)
    rationale: str | None = None


def reference_labels(metadata: ExperimentMetadata) -> tuple[Direction, Outcome, int]:
    baseline = metadata.baseline_value
    expected = metadata.expected_value
    relative_change = (expected - baseline) / max(abs(baseline), 1e-12)

    if abs(relative_change) <= metadata.direction_tolerance:
        direction: Direction = "unchanged"
    elif relative_change > 0:
        direction = "increase"
    else:
        direction = "decrease"

    if direction == "unchanged":
        outcome: Outcome = "unchanged"
    else:
        favorable = relative_change > 0 if metadata.higher_is_better else relative_change < 0
        outcome = "improved" if favorable else "degraded"

    if metadata.success_operator == ">=":
        success = int(expected >= metadata.success_threshold)
    else:
        success = int(expected <= metadata.success_threshold)
    return direction, outcome, success


def parse_prediction(text: str) -> OutcomePrediction | None:
    """Parse the last complete JSON prediction, tolerating prose and code fences."""
    decoder = json.JSONDecoder()
    candidate: OutcomePrediction | None = None
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            payload, _ = decoder.raw_decode(text[index:])
        except (json.JSONDecodeError, RecursionError):
            continue
        if not isinstance(payload, dict):
            continue
        try:
            candidate = OutcomePrediction.model_validate(payload)
        except ValueError:
            continue
    return candidate


def empty_score() -> dict[str, Any]:
    return {
        "reward": 0.0,
        "format_reward": 0.0,
        "metric_reward": 0.0,
        "outcome_reward": 0.0,
        "direction_reward": 0.0,
        "probability_reward": 0.0,
        "valid_prediction": 0.0,
        "outcome_correct": 0.0,
        "direction_correct": 0.0,
        "absolute_relative_error": None,
        "brier_score": 1.0,
        "predicted_metric_value": None,
        "predicted_direction": None,
        "predicted_outcome": None,
        "predicted_success_probability": None,
    }


def grade_prediction(metadata: ExperimentMetadata, text: str) -> dict[str, Any]:
    prediction = parse_prediction(text)
    if prediction is None:
        return empty_score()

    expected_direction, expected_outcome, success = reference_labels(metadata)
    predicted_value = float(prediction.metric_value)
    probability = float(prediction.success_probability)
    absolute_error = abs(predicted_value - metadata.expected_value)
    tolerance_scale = max(abs(metadata.expected_value) * metadata.relative_tolerance, 1e-12)

    metric_score = max(0.0, 1.0 - absolute_error / tolerance_scale)
    outcome_score = float(prediction.outcome == expected_outcome)
    direction_score = float(prediction.direction == expected_direction)
    probability_score = 1.0 - (probability - success) ** 2
    absolute_relative_error = absolute_error / max(abs(metadata.expected_value), 1e-12)

    reward = 0.10 + 0.40 * metric_score + 0.20 * outcome_score + 0.10 * direction_score + 0.20 * probability_score
    return {
        "reward": min(1.0, max(0.0, reward)),
        "format_reward": 1.0,
        "metric_reward": metric_score,
        "outcome_reward": outcome_score,
        "direction_reward": direction_score,
        "probability_reward": probability_score,
        "valid_prediction": 1.0,
        "outcome_correct": outcome_score,
        "direction_correct": direction_score,
        "absolute_relative_error": absolute_relative_error,
        "brier_score": (probability - success) ** 2,
        "predicted_metric_value": predicted_value,
        "predicted_direction": prediction.direction,
        "predicted_outcome": prediction.outcome,
        "predicted_success_probability": probability,
    }


def finite_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        result = float(value)
        return result if math.isfinite(result) else None
    return None
