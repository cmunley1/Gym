# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

from typing import Any

from fastapi import FastAPI
from grading import ExperimentMetadata, finite_float, grade_prediction

from nemo_gym.base_resources_server import (
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    SimpleResourcesServer,
)


class ResearchOutcomeResourcesServerConfig(BaseResourcesServerConfig):
    pass


class ResearchOutcomeVerifyRequest(BaseVerifyRequest):
    verifier_metadata: ExperimentMetadata


class ResearchOutcomeVerifyResponse(BaseVerifyResponse):
    task_id: str
    domain: str
    evaluation_completed: bool = True
    mask_sample: bool = False
    reward_components: dict[str, float]
    format_reward: float = 0.0
    metric_reward: float = 0.0
    outcome_reward: float = 0.0
    direction_reward: float = 0.0
    probability_reward: float = 0.0
    valid_prediction: float = 0.0
    outcome_correct: float = 0.0
    direction_correct: float = 0.0
    absolute_relative_error: float | None = None
    brier_score: float = 1.0
    predicted_metric: str | None = None
    predicted_direction: str | None = None
    predicted_outcome: str | None = None
    predicted_success_probability: float | None = None


def output_text(body: BaseVerifyRequest) -> str:
    texts: list[str] = []
    for item in body.response.output:
        if getattr(item, "type", None) != "message" or getattr(item, "role", None) != "assistant":
            continue
        for content in item.content:
            text = getattr(content, "text", None)
            if isinstance(text, str):
                texts.append(text)
    return "\n".join(texts)


class ResearchOutcomeResourcesServer(SimpleResourcesServer):
    config: ResearchOutcomeResourcesServerConfig

    def setup_webserver(self) -> FastAPI:
        return super().setup_webserver()

    async def verify(self, body: ResearchOutcomeVerifyRequest) -> ResearchOutcomeVerifyResponse:
        metadata = body.verifier_metadata
        score = grade_prediction(metadata, output_text(body))
        components = {
            "format": score["format_reward"],
            "metric": score["metric_reward"],
            "outcome": score["outcome_reward"],
            "direction": score["direction_reward"],
            "probability": score["probability_reward"],
        }
        predicted_value = score["predicted_metric_value"]
        predicted_metric = None if predicted_value is None else f"{predicted_value:g} {metadata.unit}"
        return ResearchOutcomeVerifyResponse(
            **body.model_dump(),
            reward=score["reward"],
            reward_components=components,
            task_id=metadata.task_id,
            domain=metadata.domain,
            format_reward=score["format_reward"],
            metric_reward=score["metric_reward"],
            outcome_reward=score["outcome_reward"],
            direction_reward=score["direction_reward"],
            probability_reward=score["probability_reward"],
            valid_prediction=score["valid_prediction"],
            outcome_correct=score["outcome_correct"],
            direction_correct=score["direction_correct"],
            absolute_relative_error=score["absolute_relative_error"],
            brier_score=score["brier_score"],
            predicted_metric=predicted_metric,
            predicted_direction=score["predicted_direction"],
            predicted_outcome=score["predicted_outcome"],
            predicted_success_probability=score["predicted_success_probability"],
        )


def aggregate_scores(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    metrics: dict[str, float | int] = {}
    if rows:
        for field in (
            "format_reward",
            "metric_reward",
            "outcome_reward",
            "direction_reward",
            "probability_reward",
            "valid_prediction",
            "outcome_correct",
            "direction_correct",
            "brier_score",
        ):
            metrics[f"mean/{field}"] = sum(row[field] for row in rows) / len(rows)
        errors = [finite_float(row["absolute_relative_error"]) for row in rows]
        valid_errors = [error for error in errors if error is not None]
        if valid_errors:
            metrics["mean/absolute_relative_error"] = sum(valid_errors) / len(valid_errors)
    return metrics


if __name__ == "__main__":
    ResearchOutcomeResourcesServer.run_webserver()
