# Research Outcome Predictor

A deterministic NeMo Gym single-step environment for reinforcement learning over experimental-outcome predictions. Each task gives the agent a research-paper context, a proposed method, an experimental setup, a baseline, and a success criterion. The agent predicts the primary outcome instead of reproducing a reported answer.

> **Scope:** all 24 bundled experiments and reference outcomes are synthetic. They test structured scientific reasoning and reward plumbing; they are not evidence that a model can predict real experiments accurately. Replace them with licensed, outcome-deidentified paper tasks before drawing scientific conclusions.

## Input and output

A dataset row contains OpenAI Responses API parameters and a `verifier_metadata` object. The prompt is built from:

- `paper_title` and `paper_context`: abstract/introduction/methods excerpts, not the hidden results section
- `method`: the intervention to evaluate
- `setup`: controls, protocol, sample size, and measurement procedure
- `primary_metric`, `unit`, `baseline_value`, and `higher_is_better`
- `success_threshold` and `success_operator`

Labels remain only in `verifier_metadata`: `expected_value`, tolerances, and the split/task identifiers. A real-paper task should hide the reported result and use the same measurement protocol for prediction and verification.

The agent returns one JSON object:

```json
{
  "metric_value": 24.1,
  "direction": "increase",
  "outcome": "improved",
  "success_probability": 0.8,
  "rationale": "The treatment addresses the identified loss mechanism."
}
```

`direction` is `increase`, `decrease`, or `unchanged` relative to baseline. `outcome` is `improved`, `unchanged`, or `degraded` after accounting for whether higher metric values are better. The verifier accepts a final JSON object surrounded by prose or a code fence and uses the last complete valid object.

## Reward

The scalar reward is in `[0, 1]` and every malformed answer is a completed, unmasked zero.

| Component | Weight | Definition |
| --- | ---: | --- |
| Valid schema | 0.10 | All required fields parse and values satisfy their domains |
| Primary metric | 0.40 | `max(0, 1 - abs(predicted-expected) / (abs(expected)*relative_tolerance))` |
| Outcome class | 0.20 | Exact improved/unchanged/degraded match |
| Metric direction | 0.10 | Exact increase/decrease/unchanged match |
| Success probability | 0.20 | `1 - (probability-reference_success)^2` |

The response also exposes component rewards, valid-prediction rate, absolute relative error, and Brier score for analysis. Reference direction and outcome use `direction_tolerance` (2% by default) so near-zero effects are explicitly `unchanged`.

## Dataset

Regenerate the deterministic bundled data from the resource directory:

```bash
uv run python resources_servers/research_outcome_predictor/scripts/build_dataset.py
```

- `data/example.jsonl`: two training examples for smoke tests
- `data/train.jsonl`: eight tasks for future rollout collection/training
- `data/validation.jsonl`: eight tasks for model selection
- `data/test.jsonl`: eight held-out tasks for evaluation

No split shares a `task_id`. No training is required or performed by this repository.

For real papers, create the same JSONL shape with licensed text and a reference outcome extracted from a result table. Keep the results paragraph/table out of `paper_context`. Include enough setup detail that the prediction is well-posed, and manually review tolerance and success criteria for each task.

## Run an evaluation and reward profile

Install from the repository root and create an uncommitted root `env.yaml` based on `env.example.yaml`:

```bash
uv sync --python 3.12 --extra dev
ng_run "+config_paths=[resources_servers/research_outcome_predictor/configs/research_outcome_predictor.yaml,responses_api_models/openai_model/configs/openai_model.yaml]"
```

In another terminal:

```bash
mkdir -p outputs/research-outcome-predictor
ng_collect_rollouts \
  +agent_name=research_outcome_predictor_simple_agent \
  +input_jsonl_fpath=resources_servers/research_outcome_predictor/data/test.jsonl \
  +output_jsonl_fpath=outputs/research-outcome-predictor/rollouts.jsonl \
  +num_repeats=3 +num_samples_in_parallel=2

uv run python resources_servers/research_outcome_predictor/scripts/profile_rewards.py
uv run python resources_servers/research_outcome_predictor/scripts/build_report.py
```

The legacy checkout has no built-in reward-profile command. The included standard-library profiler aligns rollouts by task ID, checks completion, aggregates reward components and token usage, and computes per-task, per-domain, and repeat-level statistics. It writes profiles next to the rollout output. The standalone HTML artifact is `resources_servers/research_outcome_predictor/artifacts/evaluation-report.html`; a copy and machine-readable summary are written under `outputs/research-outcome-predictor/`.

Set `policy_base_url`, `policy_api_key`, and `policy_model_name` for your own OpenAI-compatible endpoint. Never commit `env.yaml` or its credentials.

## Tests

From the repository root:

```bash
uv run pytest resources_servers/research_outcome_predictor/tests
uv run ruff check resources_servers/research_outcome_predictor
uv run ruff format --check resources_servers/research_outcome_predictor
```

Tests cover perfect/partial/wrong/malformed predictions, last-object parsing, lower-is-better metrics, unchanged effects, verifier completion flags, prompt-label separation, and split uniqueness.
