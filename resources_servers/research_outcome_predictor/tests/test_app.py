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
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from app import ResearchOutcomeResourcesServer, ResearchOutcomeResourcesServerConfig, ResearchOutcomeVerifyRequest
from grading import ExperimentMetadata, grade_prediction, reference_labels

from nemo_gym.openai_utils import NeMoGymResponse
from nemo_gym.server_utils import ServerClient


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture
def metadata() -> ExperimentMetadata:
    return ExperimentMetadata(
        task_id="demo-001",
        domain="energy",
        primary_metric="efficiency",
        unit="%",
        baseline_value=100.0,
        expected_value=120.0,
        higher_is_better=True,
        success_threshold=110.0,
        success_operator=">=",
        relative_tolerance=0.1,
        direction_tolerance=0.02,
    )


def response_with(text: str) -> NeMoGymResponse:
    return NeMoGymResponse(
        id="resp_test",
        created_at=0.0,
        model="fixed-text-control",
        object="response",
        output=[
            {
                "id": "msg_test",
                "content": [{"annotations": [], "text": text, "type": "output_text"}],
                "role": "assistant",
                "status": "completed",
                "type": "message",
            }
        ],
        parallel_tool_calls=False,
        tool_choice="none",
        tools=[],
    )


def request_with(metadata: ExperimentMetadata, text: str) -> ResearchOutcomeVerifyRequest:
    return ResearchOutcomeVerifyRequest(
        responses_create_params={"input": [{"role": "user", "content": "Predict the experiment"}]},
        response=response_with(text),
        verifier_metadata=metadata,
    )


def prediction(value: float = 120, probability: float = 1.0) -> str:
    return json.dumps(
        {
            "metric_value": value,
            "direction": "increase",
            "outcome": "improved",
            "success_probability": probability,
            "rationale": "The interface treatment should reduce recombination.",
        }
    )


def test_perfect_prediction_has_perfect_reward(metadata: ExperimentMetadata) -> None:
    score = grade_prediction(metadata, prediction())

    assert score["reward"] == pytest.approx(1.0)
    assert score["metric_reward"] == pytest.approx(1.0)
    assert score["outcome_reward"] == 1.0
    assert score["direction_reward"] == 1.0
    assert score["probability_reward"] == 1.0
    assert score["brier_score"] == 0.0


def test_metric_score_is_linear_inside_tolerance(metadata: ExperimentMetadata) -> None:
    score = grade_prediction(metadata, prediction(value=114, probability=1.0))

    assert score["metric_reward"] == pytest.approx(0.5)
    assert score["reward"] == pytest.approx(0.8)


def test_wrong_prediction_keeps_only_format_credit(metadata: ExperimentMetadata) -> None:
    wrong = json.dumps(
        {
            "metric_value": 80,
            "direction": "decrease",
            "outcome": "degraded",
            "success_probability": 0,
            "rationale": "Opposite outcome.",
        }
    )
    score = grade_prediction(metadata, wrong)

    assert score["reward"] == pytest.approx(0.1)
    assert score["format_reward"] == 1.0
    assert score["valid_prediction"] == 1.0


def test_malformed_prediction_is_complete_but_scores_zero(metadata: ExperimentMetadata) -> None:
    score = grade_prediction(metadata, "I cannot make a prediction.")

    assert score["reward"] == 0.0
    assert score["format_reward"] == 0.0
    assert score["brier_score"] == 1.0


def test_last_complete_prediction_wins(metadata: ExperimentMetadata) -> None:
    text = f"Earlier answer: {prediction(80, 0)}\nFinal answer:\n```json\n{prediction(120, 1)}\n```"
    score = grade_prediction(metadata, text)

    assert score["reward"] == pytest.approx(1.0)
    assert score["predicted_metric_value"] == 120.0


def test_lower_is_better_labels(metadata: ExperimentMetadata) -> None:
    lower = metadata.model_copy(
        update={
            "expected_value": 80.0,
            "higher_is_better": False,
            "success_threshold": 90.0,
            "success_operator": "<=",
        }
    )

    assert reference_labels(lower) == ("decrease", "improved", 1)


def test_unchanged_uses_relative_tolerance(metadata: ExperimentMetadata) -> None:
    unchanged = metadata.model_copy(update={"expected_value": 101.0, "success_threshold": 95.0})

    assert reference_labels(unchanged) == ("unchanged", "unchanged", 1)


@pytest.mark.asyncio
async def test_server_marks_malformed_answer_completed(metadata: ExperimentMetadata) -> None:
    server = ResearchOutcomeResourcesServer(
        config=ResearchOutcomeResourcesServerConfig(host="127.0.0.1", port=8080, entrypoint=""),
        server_client=MagicMock(spec=ServerClient),
    )

    result = await server.verify(request_with(metadata, "not json"))

    assert result.reward == 0.0
    assert result.evaluation_completed is True
    assert result.mask_sample is False
    assert set(result.reward_components) == {"format", "metric", "outcome", "direction", "probability"}


@pytest.mark.parametrize("split", ["train", "validation", "test"])
def test_dataset_is_valid_and_labels_stay_out_of_prompt(split: str) -> None:
    rows = [json.loads(line) for line in (DATA_DIR / f"{split}.jsonl").read_text().splitlines()]

    assert rows
    for row in rows:
        metadata = ExperimentMetadata.model_validate(row["verifier_metadata"])
        prompt = row["responses_create_params"]["input"][1]["content"]
        assert "expected_value" not in prompt
        assert "Reference outcome" not in prompt
        assert metadata.expected_value >= 0
        assert metadata.relative_tolerance > 0


def test_splits_have_unique_task_ids() -> None:
    task_ids = []
    for split in ("train", "validation", "test"):
        rows = [json.loads(line) for line in (DATA_DIR / f"{split}.jsonl").read_text().splitlines()]
        task_ids.extend(row["verifier_metadata"]["task_id"] for row in rows)

    assert len(task_ids) == 24
    assert len(set(task_ids)) == 24
