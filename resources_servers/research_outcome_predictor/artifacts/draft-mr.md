# Draft merge request

- **Target:** `gitlab.com/cmunley1/gym`
- **Source branch:** `feat/research-outcome-predictor`
- **Target branch:** `main`
**Title:** `feat: add research outcome prediction environment`
**Status:** Draft

> GitLab credentials are not configured on the build machine, so the requested GitLab MR could not be published. This description and the matching branch are ready for creation when a GitLab token or CLI credential is available. An authenticated draft PR has also been opened on `cmunley1/Gym` as a fallback.

## Summary

Add a deterministic single-step NeMo Gym environment that predicts structured research-experiment outcomes from synthetic paper context, proposed methods, experimental setups, baselines, and success criteria. Includes held-out evaluation and reward profiling against the user's Nemotron endpoint; no model training is performed.

## Changes

- Add structured JSON prediction parsing and deterministic component rewards.
- Add 24 synthetic tasks: 8 train, 8 validation, 8 test, and 2 examples.
- Add legacy Gym composition for `ng_run` and `ng_collect_rollouts`.
- Add task/domain/repeat reward profiling and an HTML evaluation artifact.
- Normalize nullable output statuses in the OpenAI-compatible model adapter.
- Add coverage for scoring, parsing, label leakage, completion flags, and adapter compatibility.

## Verification

- 16 scoped unit tests pass.
- Ruff lint and format checks pass.
- Three legacy servers started and passed health checks.
- Nemotron model: `nemotron-nemo-4-sm`.
- Held-out evaluation: 8 tasks × 3 repeats = 24 rollouts.
- Measured: 24/24; failed: 0; masked: 0; profiling completion: 100%.
- Mean reward: `0.431717`; median: `0.423950`; reward SD: `0.351478`.
- Valid predictions: `66.7%`; outcome/direction accuracy: `45.8%`.
- Mean Brier score: `0.580871`; mean total tokens: `1156.0`.
- Repeat-level 95% normal approximation: `[0.371967, 0.491467]`.

## Evidence

- `evaluation-report.html`: standalone results dashboard and reproduction commands.
- `evaluation-summary.json`: machine-readable metrics and per-task profiles.
- Raw rollouts and credentials are intentionally excluded from the MR.

## Scope and limitations

All bundled experiments and reference outcomes are synthetic. These results evaluate environment correctness, structured-output reliability, and reward plumbing; they do not establish real-world scientific predictive accuracy. Replace synthetic tasks with licensed, outcome-deidentified research papers before drawing scientific conclusions.
