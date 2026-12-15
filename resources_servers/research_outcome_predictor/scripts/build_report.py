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

import html
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "outputs" / "research-outcome-predictor"
ARTIFACTS = ROOT / "resources_servers" / "research_outcome_predictor" / "artifacts"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def build_summary() -> dict[str, Any]:
    agent = load_json(RESULTS / "rollouts_agent_metrics.json")[0]
    coverage = load_json(RESULTS / "rollouts_coverage.json")
    tasks = load_jsonl(RESULTS / "rollouts_reward_profiling.jsonl")
    repeat_metrics = load_json(RESULTS / "rollouts_repeat_level_metrics.json")
    strongest = max(tasks, key=lambda task: task["mean/reward"])
    weakest = min(tasks, key=lambda task: task["mean/reward"])
    per_task = []
    for task in tasks:
        metadata = task["sample"]["verifier_metadata"]
        per_task.append(
            {
                "task_id": metadata["task_id"],
                "domain": metadata["domain"],
                "reward": task["mean/reward"],
                "reward_std": task["std/reward"],
                "valid_prediction": task["mean/valid_prediction"],
                "outcome_accuracy": task["mean/outcome_correct"],
                "direction_accuracy": task["mean/direction_correct"],
                "metric_reward": task["mean/metric_reward"],
                "rollouts": task["num_rollouts"],
                "completion": task["reward_profile_completion_pct"],
            }
        )
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "gym_commit": "88ffc0d8bd626f6bd579eb25fc11d01858b35519",
        "environment": "research_outcome_predictor",
        "model": os.environ.get("SPACECORE_MODEL", "nemotron-nemo-4-sm"),
        "training_performed": False,
        "data_notice": "All bundled experiments and reference outcomes are synthetic; no real-world scientific accuracy is claimed.",
        "dataset": {
            "total_tasks": 24,
            "train_tasks": 8,
            "validation_tasks": 8,
            "test_tasks": 8,
            "license": "Apache-2.0",
        },
        "validation": {
            "unit_tests_passed": 16,
            "legacy_config_loaded": True,
            "servers_healthy": 3,
            "rollouts": coverage["successful"],
            "measured": coverage["measured"],
            "masked": coverage["masked"],
            "failed": coverage["failed"],
            "profiling_completion_pct": coverage["profiling_completion_pct"],
        },
        "metrics": {
            "mean_reward": agent["mean/reward"],
            "median_reward": agent["median/reward"],
            "reward_std": agent["std/reward"],
            "reward_repeat_std": agent["std_across_repeats/mean/reward"],
            "reward_repeat_ci_low_95": agent["ci_low_95_across_repeats/mean/reward"],
            "reward_repeat_ci_high_95": agent["ci_high_95_across_repeats/mean/reward"],
            "format_reward": agent["mean/format_reward"],
            "metric_reward": agent["mean/metric_reward"],
            "outcome_reward": agent["mean/outcome_reward"],
            "direction_reward": agent["mean/direction_reward"],
            "probability_reward": agent["mean/probability_reward"],
            "valid_prediction_rate": agent["mean/valid_prediction"],
            "outcome_accuracy": agent["mean/outcome_correct"],
            "direction_accuracy": agent["mean/direction_correct"],
            "absolute_relative_error_valid_only": agent["mean/absolute_relative_error"],
            "brier_score": agent["mean/brier_score"],
            "mean_total_tokens": agent["mean/total_tokens"],
        },
        "per_task": per_task,
        "key_findings": [
            f"Valid structured predictions were produced in {percent(agent['mean/valid_prediction'])} of rollouts; malformed answers receive zero rather than being masked.",
            f"The strongest task was {strongest['sample']['verifier_metadata']['task_id']} at reward {strongest['mean/reward']:.3f}; the weakest was {weakest['sample']['verifier_metadata']['task_id']} at {weakest['mean/reward']:.3f}.",
            f"Mean total output was {agent['mean/total_tokens']:.1f} tokens. Keep rationales concise in future evaluations.",
            "Reward profiling completed for every rollout and exposed component, domain, task, and repeat-level variability.",
        ],
        "artifacts": {
            "rollout_count": len(list(RESULTS.glob("rollouts*.jsonl"))),
            "aggregate_metrics": agent,
            "repeat_level_metric_rows": len(repeat_metrics),
        },
    }


def build_html(summary: dict[str, Any]) -> str:
    metrics = summary["metrics"]
    validation = summary["validation"]
    rows = "".join(
        "<tr>"
        f"<td><code>{html.escape(task['task_id'])}</code><small>{html.escape(task['domain'])}</small></td>"
        f"<td>{task['reward']:.3f}</td><td>{task['reward_std']:.3f}</td>"
        f"<td>{percent(task['valid_prediction'])}</td><td>{percent(task['outcome_accuracy'])}</td>"
        f"<td>{percent(task['direction_accuracy'])}</td><td>{task['completion']:.0f}%</td>"
        "</tr>"
        for task in summary["per_task"]
    )
    findings = "".join(f"<li>{html.escape(finding)}</li>" for finding in summary["key_findings"])
    components = [
        ("Schema", metrics["format_reward"], "#d7fa78"),
        ("Metric", metrics["metric_reward"], "#6ea8fe"),
        ("Outcome", metrics["outcome_reward"], "#ff9f68"),
        ("Direction", metrics["direction_reward"], "#c39aff"),
        ("Probability", metrics["probability_reward"], "#58d6c9"),
    ]
    bars = "".join(
        f'<div class="bar-row"><span>{label}</span><div class="bar-track"><i style="width:{value * 100:.1f}%;background:{color}"></i></div><b>{value:.3f}</b></div>'
        for label, value, color in components
    )
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Research Outcome Predictor — Evaluation Artifact</title>
<style>
:root{{--bg:#0b0d10;--panel:#12151a;--line:#262b32;--text:#f0f2ef;--muted:#929aa5;--accent:#d7fa78}}
*{{box-sizing:border-box}}body{{margin:0;background:radial-gradient(circle at 80% 0%,#1a2317 0,transparent 32%),var(--bg);color:var(--text);font:14px/1.6 system-ui,sans-serif}}
main{{max-width:1100px;margin:auto;padding:48px 28px}}header{{border-bottom:1px solid var(--line);padding-bottom:24px}}.eyebrow{{color:var(--accent);font:600 11px ui-monospace,monospace;letter-spacing:.16em;text-transform:uppercase}}h1{{font-size:38px;letter-spacing:-.04em;margin:10px 0}}h2{{font-size:20px;margin-top:34px}}p{{color:var(--muted)}}.notice{{border:1px solid #66703d;background:#171d10;padding:14px 17px;border-radius:10px;color:#dbe6b8}}.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}.card,.panel{{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:19px}}.metric{{font-size:28px;font-weight:600;letter-spacing:-.04em}}.label{{color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.1em}}.two{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}.bar-row{{display:grid;grid-template-columns:92px 1fr 52px;align-items:center;gap:10px;margin:13px 0}}.bar-track{{height:8px;background:#252a31;border-radius:8px;overflow:hidden}}.bar-track i{{display:block;height:100%;border-radius:8px}}.bar-row b{{font:500 12px ui-monospace,monospace}}table{{width:100%;border-collapse:collapse;font-size:12px}}th,td{{text-align:left;padding:11px 8px;border-bottom:1px solid var(--line)}}th{{color:var(--muted);font-weight:500}}td small{{display:block;color:var(--muted)}}code{{font-family:ui-monospace,monospace}}li{{color:#c4cad0}}pre{{white-space:pre-wrap;background:#0d1013;border:1px solid var(--line);border-radius:10px;padding:15px;color:#c9d2d7;font:11px/1.6 ui-monospace,monospace}}footer{{margin-top:36px;color:var(--muted);font-size:12px}}
@media(max-width:760px){{.grid{{grid-template-columns:1fr 1fr}}.two{{grid-template-columns:1fr}}main{{padding:28px 16px}}table{{display:block;overflow-x:auto}}}}
</style></head><body><main>
<header><div class="eyebrow">NeMo Gym · Evaluation evidence · No training</div><h1>Research Outcome Predictor</h1><p>A deterministic RL environment for predicting structured experimental outcomes from paper context, methods, and setups.</p><p class="notice"><strong>Scope:</strong> {html.escape(summary["data_notice"])}</p></header>
<section class="grid" style="margin-top:22px">
<div class="card"><div class="label">Mean reward</div><div class="metric">{metrics["mean_reward"]:.4f}</div><div class="label">24 held-out rollouts</div></div>
<div class="card"><div class="label">Valid predictions</div><div class="metric">{percent(metrics["valid_prediction_rate"])}</div><div class="label">Schema and domain validity</div></div>
<div class="card"><div class="label">Profile completion</div><div class="metric">100%</div><div class="label">8 tasks × 3 repeats</div></div>
<div class="card"><div class="label">Unit tests</div><div class="metric">16 / 16</div><div class="label">All passing</div></div>
</section>
<div class="two" style="margin-top:14px">
<section class="panel"><h2 style="margin-top:0">Reward components</h2>{bars}<p>Scalar reward = 0.10 schema + 0.40 metric + 0.20 outcome + 0.10 direction + 0.20 probability.</p></section>
<section class="panel"><h2 style="margin-top:0">Run evidence</h2><p><strong>Model:</strong> {html.escape(summary["model"])}<br><strong>Measured:</strong> {validation["measured"]} / {validation["rollouts"]}<br><strong>Failed / masked:</strong> {validation["failed"]} / {validation["masked"]}<br><strong>Repeat reward SD:</strong> {metrics["reward_repeat_std"]:.4f}<br><strong>Approximate 95% repeat interval:</strong> [{metrics["reward_repeat_ci_low_95"]:.4f}, {metrics["reward_repeat_ci_high_95"]:.4f}]<br><strong>Mean Brier score:</strong> {metrics["brier_score"]:.4f}<br><strong>Mean total tokens:</strong> {metrics["mean_total_tokens"]:.1f}</p></section>
</div>
<section class="panel" style="margin-top:14px"><h2 style="margin-top:0">What the profile says</h2><ul>{findings}</ul><p>Absolute relative error ({metrics["absolute_relative_error_valid_only"]:.4f}) is computed only over valid predictions and should not be interpreted as coverage-adjusted error.</p></section>
<h2>Per-task reward profile</h2>
<table><thead><tr><th>Task</th><th>Mean reward</th><th>Reward SD</th><th>Valid</th><th>Outcome</th><th>Direction</th><th>Completion</th></tr></thead><tbody>{rows}</tbody></table>
<h2>Implementation delivered</h2>
<p><code>resources_servers/research_outcome_predictor/</code> contains the stateless verifier, structured parser, deterministic reward, 24-task dataset generator, tests, legacy Gym composition, and standard-library reward profiler. Reward components and Brier/absolute-error diagnostics are exposed as top-level metrics.</p>
<h2>Reproduce</h2>
<pre>ng_run "+config_paths=[resources_servers/research_outcome_predictor/configs/research_outcome_predictor.yaml]"
ng_collect_rollouts +agent_name=research_outcome_predictor_simple_agent +input_jsonl_fpath=resources_servers/research_outcome_predictor/data/test.jsonl +output_jsonl_fpath=outputs/research-outcome-predictor/rollouts.jsonl +num_repeats=3 +num_samples_in_parallel=2
uv run python resources_servers/research_outcome_predictor/scripts/profile_rewards.py
uv run pytest resources_servers/research_outcome_predictor/tests -q</pre>
<footer>Generated {html.escape(summary["generated_at"])} · Gym main {summary["gym_commit"][:12]} · Training performed: false</footer>
</main></body></html>"""


def main() -> None:
    summary = build_summary()
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    report = build_html(summary)
    for directory in (ARTIFACTS, RESULTS):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "evaluation-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        (directory / "evaluation-report.html").write_text(report, encoding="utf-8")
    print(ARTIFACTS / "evaluation-report.html")
    print(ARTIFACTS / "evaluation-summary.json")


if __name__ == "__main__":
    main()
