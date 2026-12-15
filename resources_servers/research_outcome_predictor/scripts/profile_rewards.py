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

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "outputs" / "research-outcome-predictor"
NUMERIC_FIELDS = (
    "format_reward",
    "metric_reward",
    "outcome_reward",
    "direction_reward",
    "probability_reward",
    "valid_prediction",
    "outcome_correct",
    "direction_correct",
    "brier_score",
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def spread(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def describe(values: list[float]) -> dict[str, float]:
    return {
        "mean": mean(values),
        "median": statistics.median(values) if values else 0.0,
        "std": spread(values),
        "min": min(values) if values else 0.0,
        "max": max(values) if values else 0.0,
    }


def metric_dict(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    metrics: dict[str, float | int] = {}
    for field in NUMERIC_FIELDS:
        metrics[f"mean/{field}"] = mean([float(row[field]) for row in rows])
    errors = [row["absolute_relative_error"] for row in rows if row["absolute_relative_error"] is not None]
    valid_errors = [float(value) for value in errors if isinstance(value, int | float) and math.isfinite(value)]
    metrics["mean/absolute_relative_error"] = mean(valid_errors)
    return metrics


def profile(input_path: Path, rollout_path: Path, repeats: int) -> dict[str, Any]:
    tasks = load_jsonl(input_path)
    rollouts = load_jsonl(rollout_path)
    task_order = {row["verifier_metadata"]["task_id"]: index for index, row in enumerate(tasks)}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in rollouts:
        metadata = row.get("verifier_metadata") or {}
        task_id = metadata.get("task_id") or row.get("task_id")
        if task_id not in task_order:
            raise ValueError(f"Rollout has no matching test task ID: {task_id!r}")
        if len(grouped[task_id]) >= repeats:
            raise ValueError(f"Too many rollouts for {task_id}; expected at most {repeats}")
        grouped[task_id].append(row)

    profile_rows: list[dict[str, Any]] = []
    repeat_rewards: dict[int, list[float]] = defaultdict(list)
    for task_index, task in enumerate(tasks):
        metadata = task["verifier_metadata"]
        task_id = metadata["task_id"]
        rows = grouped[task_id]
        profile_row: dict[str, Any] = {
            "task_index": task_index,
            "rollout_index": None,
            "sample": {"verifier_metadata": metadata},
            "num_rollouts": len(rows),
            "reward_profile_completion_pct": 100.0 * len(rows) / repeats,
        }
        for field in NUMERIC_FIELDS + ("reward",):
            values = [float(row[field]) for row in rows]
            stats = describe(values)
            profile_row[f"mean/{field}"] = stats["mean"]
            profile_row[f"median/{field}"] = stats["median"]
            profile_row[f"std/{field}"] = stats["std"]
        profile_rows.append(profile_row)
        for repeat_index, row in enumerate(rows):
            repeat_rewards[repeat_index].append(float(row["reward"]))

    rewards = [float(row["reward"]) for row in rollouts]
    agent_metrics = metric_dict(rollouts)
    reward_stats = describe(rewards)
    agent_metrics.update(
        {
            "mean/reward": reward_stats["mean"],
            "median/reward": reward_stats["median"],
            "std/reward": reward_stats["std"],
            "min/reward": reward_stats["min"],
            "max/reward": reward_stats["max"],
        }
    )
    usage_tokens = []
    for row in rollouts:
        usage = (row.get("response") or {}).get("usage") or {}
        total = usage.get("total_tokens")
        if isinstance(total, int | float):
            usage_tokens.append(float(total))
    agent_metrics["mean/total_tokens"] = mean(usage_tokens)

    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rollouts:
        metadata = row.get("verifier_metadata") or {}
        by_domain[str(metadata.get("domain") or row.get("domain") or "unknown")].append(row)
    agent_metrics.update(
        {
            f"domain/{domain}/mean/reward": mean([float(row["reward"]) for row in rows])
            for domain, rows in by_domain.items()
        }
    )

    repeat_rows = []
    for repeat_index in sorted(repeat_rewards):
        values = repeat_rewards[repeat_index]
        repeat_rows.append({"rollout_index": repeat_index, "mean/reward": mean(values), "num_rollouts": len(values)})
    repeat_means = [row["mean/reward"] for row in repeat_rows]
    repeat_mean = mean(repeat_means)
    repeat_std = spread(repeat_means)
    repeat_radius = 1.96 * repeat_std / math.sqrt(len(repeat_means)) if repeat_means else 0.0
    agent_metrics.update(
        {
            "std_across_repeats/mean/reward": repeat_std,
            "ci_low_95_across_repeats/mean/reward": repeat_mean - repeat_radius,
            "ci_high_95_across_repeats/mean/reward": repeat_mean + repeat_radius,
        }
    )

    expected = len(tasks) * repeats
    masked = sum(bool(row.get("mask_sample")) for row in rollouts)
    completion = 100.0 * len(rollouts) / expected if expected else 0.0
    coverage = {
        "expected": expected,
        "successful": len(rollouts),
        "measured": len(rollouts) - masked,
        "masked": masked,
        "failed": expected - len(rollouts),
        "profiling_completion_pct": completion,
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "rollouts_agent_metrics.json").write_text(
        json.dumps([agent_metrics], indent=2) + "\n", encoding="utf-8"
    )
    (RESULTS / "rollouts_coverage.json").write_text(json.dumps(coverage, indent=2) + "\n", encoding="utf-8")
    (RESULTS / "rollouts_repeat_level_metrics.json").write_text(
        json.dumps(repeat_rows, indent=2) + "\n", encoding="utf-8"
    )
    (RESULTS / "rollouts_aggregate_metrics.json").write_text(
        json.dumps([{"key_metrics": agent_metrics}], indent=2) + "\n", encoding="utf-8"
    )
    with (RESULTS / "rollouts_reward_profiling.jsonl").open("w", encoding="utf-8") as handle:
        for row in profile_rows:
            handle.write(json.dumps(row) + "\n")

    summary = {
        "completion": coverage,
        "metrics": agent_metrics,
        "per_domain_reward": {domain: agent_metrics[f"domain/{domain}/mean/reward"] for domain in by_domain},
        "method": "Legacy rollout profiler: task-ID alignment, per-task occurrences, component aggregates, repeat statistics, token usage.",
    }
    (RESULTS / "reward_profile_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--inputs", type=Path, default=ROOT / "resources_servers/research_outcome_predictor/data/test.jsonl"
    )
    parser.add_argument("--rollouts", type=Path, default=RESULTS / "rollouts.jsonl")
    parser.add_argument("--num-repeats", type=int, default=3)
    args = parser.parse_args()
    if args.num_repeats < 1:
        raise ValueError("--num-repeats must be positive")
    summary = profile(args.inputs, args.rollouts, args.num_repeats)
    print(json.dumps(summary["completion"], indent=2))
    print(
        json.dumps(
            {key: summary["metrics"][key] for key in ("mean/reward", "std/reward", "mean/valid_prediction")}, indent=2
        )
    )


if __name__ == "__main__":
    main()
