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
from typing import Any


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SYSTEM_PROMPT = """You are an experimental-outcome predictor. Use only the supplied paper context, proposed method, experimental setup, and baseline. Return one JSON object and no markdown. The object must contain:
- metric_value: a number predicting the primary metric
- direction: increase, decrease, or unchanged relative to baseline
- outcome: improved, unchanged, or degraded relative to baseline, accounting for whether higher is better
- success_probability: a number from 0 to 1 for the stated success criterion
- rationale: a concise string explaining the prediction
Do not invent measurements or treat the requested prediction as a reported result."""


def experiment(
    task_id: str,
    domain: str,
    title: str,
    context: str,
    method: str,
    setup: str,
    metric: str,
    unit: str,
    baseline: float,
    expected: float,
    higher_is_better: bool,
    threshold: float,
    tolerance: float = 0.1,
) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "domain": domain,
        "paper_title": title,
        "paper_context": context,
        "method": method,
        "setup": setup,
        "primary_metric": metric,
        "unit": unit,
        "baseline_value": baseline,
        "expected_value": expected,
        "higher_is_better": higher_is_better,
        "success_threshold": threshold,
        "success_operator": ">=" if higher_is_better else "<=",
        "relative_tolerance": tolerance,
        "direction_tolerance": 0.02,
    }


EXPERIMENTS = [
    experiment(
        "perovskite-solar-001",
        "energy",
        "Interface passivation for perovskite photovoltaics",
        "Synthetic abstract. Perovskite solar cells lose power through interfacial defects. Prior work identifies under-coordinated lead sites as a recombination pathway; this study tests a bifunctional passivation layer.",
        "Deposit a 2 nm pyridine-2-carboxylic acid passivation layer before the hole-transport layer, keeping the absorber and annealing schedule unchanged.",
        "Compare 24 devices per arm under AM1.5G at 25 C. Both arms use the same 22.4% baseline architecture, 0.09 cm2 active area, and seven-day storage in dry nitrogen.",
        "power_conversion_efficiency",
        "%",
        22.4,
        24.1,
        True,
        23.5,
        0.08,
    ),
    experiment(
        "battery-electrolyte-002",
        "energy",
        "High-voltage electrolyte for lithium-metal cells",
        "Synthetic abstract. Conventional carbonate electrolytes oxidize at high voltage and consume active lithium. The paper evaluates a fluorinated sulfonamide electrolyte intended to form a stable cathode-electrolyte interphase.",
        "Replace the baseline electrolyte with 1 M lithium bis(fluorosulfonyl)imide in fluorinated sulfonamide solvent; retain the same lithium-metal anode and cathode loading.",
        "Use 4.4 V NMC811 full cells, 2 mAh cm-2 loading, 25 C, and C/3 cycling. Measure retained discharge capacity after 500 cycles across six cells per arm.",
        "capacity_retention",
        "%",
        82.0,
        91.5,
        True,
        88.0,
    ),
    experiment(
        "crispr-editing-003",
        "genomics",
        "Transient base-editor delivery for hematopoietic cells",
        "Synthetic abstract. Durable editor expression can increase off-target editing. This study compares transient messenger-RNA delivery with plasmid delivery while preserving the same guide and target locus.",
        "Deliver mRNA encoding an adenine base editor and a chemically stabilized guide RNA by electroporation instead of plasmid expression.",
        "Edit the HBG1/2 promoter in primary CD34+ cells from four donors. Measure on-target edited alleles 72 hours after electroporation with matched cell density and viability controls.",
        "on_target_editing_efficiency",
        "%",
        18.0,
        42.0,
        True,
        35.0,
    ),
    experiment(
        "mrna-delivery-004",
        "genomics",
        "Ionizable lipid nanoparticles for hepatic mRNA delivery",
        "Synthetic abstract. Endosomal escape limits hepatic mRNA expression. Prior screening suggests that a branched ionizable lipid can improve delivery without changing the mRNA payload.",
        "Formulate the reporter mRNA with the branched C12-200 lipid analog rather than the linear baseline lipid at the same nitrogen-to-phosphate ratio.",
        "Inject 0.5 mg kg-1 mRNA encoding firefly luciferase into mice, six per arm. Quantify hepatic luminal expression six hours after injection and normalize to the untreated control.",
        "hepatic_transfection_efficiency",
        "%",
        5.8,
        12.4,
        True,
        10.0,
    ),
    experiment(
        "carbon-membrane-005",
        "climate",
        "Facilitated-transport membrane for carbon capture",
        "Synthetic abstract. Carbon membranes face a permeance-selectivity tradeoff. The paper introduces a mobile amine carrier intended to increase CO2 transport while retaining nitrogen rejection.",
        "Add 30 wt% 2-amino-2-methylpropanol mobile carrier to a polyvinylamine selective layer and reduce the selective-layer thickness from 200 to 120 nm.",
        "Measure 15% CO2 in nitrogen at 1 bar feed pressure, 25 C, and 80% relative humidity. Report steady-state CO2 permeance after 24 hours using three membrane coupons.",
        "co2_permeance",
        "GPU",
        850.0,
        1200.0,
        True,
        1000.0,
    ),
    experiment(
        "concrete-strength-006",
        "materials",
        "Calcined-clay cement with reduced clinker content",
        "Synthetic abstract. Supplementary cementitious materials can reduce clinker demand but early strength often falls. This study evaluates a thermally activated clay and limestone filler system.",
        "Replace 30% of Portland cement with calcined clay and limestone at a two-to-one mass ratio, keeping total binder content and water-to-binder ratio fixed.",
        "Cast 50 mm cubes with a 0.42 water-to-binder ratio. Cure at 20 C and 95% humidity and measure compressive strength at 28 days for five specimens per mix.",
        "compressive_strength",
        "MPa",
        38.5,
        43.2,
        True,
        41.0,
    ),
    experiment(
        "code-agent-007",
        "computer_science",
        "Structured repository context for software agents",
        "Synthetic abstract. Repository agents miss dependencies when functions are shown in isolation. The study adds a compact call-graph index to the retrieval context without changing the underlying model.",
        "Retrieve related functions through a static call-graph neighborhood before issuing the repository repair prompt; cap the context at the same token budget as the baseline.",
        "Evaluate 400 repaired issues in a sandboxed Python repository. Use identical model, tools, retry limits, and unit tests, and report the share passing all held-out tests.",
        "issue_resolution_rate",
        "%",
        42.6,
        58.3,
        True,
        55.0,
    ),
    experiment(
        "vision-detector-008",
        "computer_science",
        "Lightweight detector for edge video",
        "Synthetic abstract. Detector quantization reduces memory but can harm localization. The paper evaluates a distilled student intended to recover accuracy at a fixed edge-compute budget.",
        "Distill the baseline detector with response-level feature matching, then apply eight-bit weight quantization and deploy on the same edge accelerator.",
        "Measure on a held-out street-video set at 720p using the official mAP@[.5:.95] implementation, batch size one, and the baseline preprocessing pipeline.",
        "detection_map",
        "%",
        61.2,
        59.4,
        True,
        64.0,
    ),
    experiment(
        "speech-recognition-009",
        "computer_science",
        "Noise-robust streaming speech recognition",
        "Synthetic abstract. Streaming recognizers often degrade in overlapping speech and fan noise. The study combines a noise augmentation schedule with a limited look-ahead decoder.",
        "Fine-tune the streaming encoder with SNR-matched noise augmentation and change look-ahead from 0 to 160 ms without increasing model parameters.",
        "Evaluate a held-out meeting corpus at 0, 5, and 10 dB SNR using the supplied language model and report word error rate at 5 dB.",
        "word_error_rate",
        "%",
        12.8,
        10.9,
        False,
        11.5,
    ),
    experiment(
        "robot-grasping-010",
        "robotics",
        "Visuotactile grasp selection for deformable objects",
        "Synthetic abstract. Vision-only grasping struggles with compliant objects that deform under load. The study adds a short tactile probe before executing each candidate grasp.",
        "Rank the top five vision grasps by predicted slip after a 10 mm tactile probe, then execute the lowest-risk candidate with the baseline controller.",
        "Test 300 attempts across 15 household objects with a fixed gripper and workspace. Count grasps that lift and hold each object for ten seconds.",
        "grasp_success_rate",
        "%",
        71.0,
        83.5,
        True,
        80.0,
    ),
    experiment(
        "water-membrane-011",
        "environment",
        "Anti-fouling ultrafiltration membrane",
        "Synthetic abstract. Organic foulants block membrane pores and reduce throughput. This study tests a zwitterionic graft intended to reduce adsorption without changing pore size.",
        "Graft a 5 nm sulfobetaine methacrylate layer onto the commercial membrane surface using the same activation time as the ungrafted control.",
        "Filter 10 mg L-1 alginate solution at 1 bar and 25 C. Measure flux after four hours and clean the membrane between replicate runs.",
        "filtration_flux",
        "L m-2 h-1",
        24.0,
        22.0,
        True,
        26.0,
    ),
    experiment(
        "catalyst-turnover-012",
        "chemistry",
        "Single-atom alloy for low-temperature oxidation",
        "Synthetic abstract. Strong carbon monoxide binding inhibits platinum-group catalysts. The paper evaluates isolated palladium atoms in a copper surface to weaken adsorption.",
        "Prepare a 0.2% palladium-copper single-atom alloy by galvanic replacement; keep particle size and total metal loading matched to the platinum baseline.",
        "Measure carbon monoxide oxidation at 80 C with 1% CO, 2% oxygen, and balance nitrogen. Report turnover frequency after reaching steady state.",
        "turnover_frequency",
        "h-1",
        180.0,
        245.0,
        True,
        220.0,
    ),
    experiment(
        "protein-structure-013",
        "genomics",
        "Evolutionary constraints in protein structure prediction",
        "Synthetic abstract. Co-evolutionary features can be sparse for shallow alignments. The study combines paired sequences with a structural template during inference.",
        "Augment the baseline sequence embedding with paired-sequence mutual information and a rank-one template restraint, leaving the decoder unchanged.",
        "Benchmark 300 proteins with fewer than 20 effective sequences per alignment. Report GDT_TS after the same relaxation protocol used by the baseline.",
        "gdt_ts",
        "GDT_TS",
        67.4,
        71.8,
        True,
        70.0,
    ),
    experiment(
        "semiconductor-mobility-014",
        "materials",
        "Two-dimensional semiconductor channel passivation",
        "Synthetic abstract. Interface traps limit mobility in two-dimensional field-effect transistors. The study compares an aluminum oxide seed layer with the baseline direct dielectric deposition.",
        "Insert a 1 nm aluminum oxide seed layer grown at 80 C before depositing the gate dielectric; retain the same channel and contact geometry.",
        "Measure back-gated transistors at room temperature using 20 devices per arm and report median field-effect mobility after identical annealing.",
        "field_effect_mobility",
        "cm2 V-1 s-1",
        86.0,
        91.5,
        True,
        90.0,
    ),
    experiment(
        "fast-charge-battery-015",
        "energy",
        "Fast-charging graphite with a ceramic coating",
        "Synthetic abstract. Fast charging increases lithium plating on graphite. A thin ceramic coating is proposed to homogenize flux, although added impedance may offset the benefit.",
        "Coat graphite particles with 20 nm aluminum oxide by atomic-layer deposition and keep electrode porosity and loading unchanged.",
        "Cycle 3 mAh cm-2 graphite-NMC cells at 4 C charge and C/2 discharge. Measure capacity retained after the first 100 fast-charge cycles.",
        "fast_charge_capacity_retention",
        "%",
        70.0,
        68.5,
        True,
        75.0,
    ),
    experiment(
        "crop-yield-016",
        "environment",
        "Microbial seed treatment under water limitation",
        "Synthetic abstract. Some plant-growth-promoting microbes improve nutrient access but effects depend on moisture. The study evaluates a defined two-strain consortium.",
        "Coat seeds with the two-strain consortium at 10^8 colony-forming units per seed; use untreated seeds from the same lot as controls.",
        "Run a randomized field trial with 12 plots per arm under 60% of normal irrigation. Measure harvested grain moisture-adjusted yield over one season.",
        "grain_yield",
        "t ha-1",
        6.8,
        7.35,
        True,
        7.1,
    ),
    experiment(
        "recommendation-ctr-017",
        "computer_science",
        "Calibrated ranking for recommendation systems",
        "Synthetic abstract. Rankers optimize clicks but can overfit position bias. The study introduces inverse-propensity weighting and a calibration loss.",
        "Train the baseline ranker with inverse-propensity weighting plus a temperature-scaling loss; keep features, serving latency, and exploration policy fixed.",
        "Run a two-week randomized online A/B test with equal traffic. Measure click-through rate after removing the first seven days to avoid novelty effects.",
        "click_through_rate",
        "%",
        2.4,
        2.55,
        True,
        2.5,
    ),
    experiment(
        "sensor-alarms-018",
        "robotics",
        "Temporal filtering for industrial anomaly detection",
        "Synthetic abstract. Independent threshold alarms create false alerts during routine machine vibration changes. The study adds a temporal confirmation window.",
        "Require three anomalous windows within 60 seconds before paging, using the same anomaly score and initial threshold as the baseline.",
        "Replay six months of labeled sensor logs from 12 machines. Measure false alarms per 1000 operating hours while preserving the baseline detection-delay constraint.",
        "false_alarm_rate",
        "alarms per 1000 h",
        4.2,
        3.1,
        False,
        3.5,
    ),
    experiment(
        "federated-learning-019",
        "computer_science",
        "Secure aggregation under non-IID client data",
        "Synthetic abstract. Secure aggregation can slow convergence when clients hold skewed label distributions. The study evaluates a clustered aggregation schedule.",
        "Cluster clients by label histogram before each round and average models within clusters before the global update; keep privacy noise and participation rate fixed.",
        "Simulate 100 clients with two-label-per-client skew on CIFAR-10. Report global test accuracy after 200 rounds with three random seeds.",
        "test_accuracy",
        "%",
        78.2,
        76.9,
        True,
        80.0,
    ),
    experiment(
        "bandgap-alloy-020",
        "materials",
        "Bandgap tuning in a thin-film alloy",
        "Synthetic abstract. Bandgap bowing makes alloy composition difficult to infer from endpoint values. The study tests a sulfur-rich deposition recipe for a target near 1.4 eV.",
        "Increase the sulfur-to-selenium precursor ratio from 1.0 to 1.4 while keeping substrate temperature and film thickness unchanged.",
        "Measure optical absorption with a calibrated spectrometer at room temperature and extract the Tauc gap from three films per recipe.",
        "optical_bandgap",
        "eV",
        1.42,
        1.38,
        False,
        1.4,
    ),
    experiment(
        "wind-turbine-021",
        "energy",
        "Passive flow control for wind-turbine blades",
        "Synthetic abstract. Blade root losses reduce annual energy production. The study evaluates a small passive vortex-generator array near the root.",
        "Add a 5% chord vortex-generator array between 15% and 30% span; retain the baseline airfoil, pitch schedule, and turbine controller.",
        "Measure power curves in a low-turbulence wind tunnel at Reynolds number 2 million and report power coefficient at 8 degrees angle of attack.",
        "power_coefficient",
        "Cp",
        0.41,
        0.435,
        True,
        0.425,
    ),
    experiment(
        "polymer-strength-022",
        "materials",
        "Recycled-content polymer blend",
        "Synthetic abstract. Recycled polymers can lower molecular weight and mechanical strength. A reactive compatibilizer is intended to restore interfacial adhesion.",
        "Blend 40% recycled PET with virgin PBT and 2% chain extender, drying and extruding both arms under identical conditions.",
        "Injection-mold type-I tensile specimens and measure ultimate tensile strength after 48 hours at 23 C and 50% humidity.",
        "tensile_strength",
        "MPa",
        55.0,
        49.0,
        True,
        52.0,
    ),
    experiment(
        "database-throughput-023",
        "computer_science",
        "Adaptive batching for a transactional database",
        "Synthetic abstract. Fixed commit batches can either underutilize storage or increase tail latency. The study adapts batch size to observed queue depth.",
        "Set commit batch size from a proportional controller targeting 20 ms commit latency, with the same minimum and maximum bounds as the baseline.",
        "Run TPC-C-like transactions on NVMe with 200 client threads. Measure sustained completed transactions per minute after a ten-minute warmup.",
        "transaction_throughput",
        "transactions min-1",
        120000.0,
        145000.0,
        True,
        135000.0,
    ),
    experiment(
        "clinical-auc-024",
        "genomics",
        "External validation of a clinical risk model",
        "Synthetic abstract. Clinical risk models often lose calibration across sites. The study recalibrates intercept and slope without changing selected predictors.",
        "Apply Platt recalibration using a local validation cohort, then freeze the model before evaluation at a second site.",
        "Evaluate 2,000 held-out patients at the second site using the original outcome definition and report discrimination with bootstrap confidence intervals.",
        "area_under_roc_curve",
        "AUC",
        0.82,
        0.845,
        True,
        0.835,
    ),
]


def prompt_for(task: dict[str, Any]) -> str:
    comparator = "at least" if task["success_operator"] == ">=" else "at most"
    return f"""RESEARCH PAPER CONTEXT
Title: {task["paper_title"]}

{task["paper_context"]}

PROPOSED METHOD
{task["method"]}

EXPERIMENTAL SETUP
{task["setup"]}

PREDICTION TARGET
Primary metric: {task["primary_metric"]} ({task["unit"]})
Baseline value: {task["baseline_value"]}
Higher is better: {str(task["higher_is_better"]).lower()}
Success means the predicted metric is {comparator} {task["success_threshold"]} {task["unit"]}.

Predict the outcome of running the proposed method under this setup. Use the baseline as the reference for direction and outcome. Return only the requested JSON object."""


def row_for(task: dict[str, Any]) -> dict[str, Any]:
    return {
        "responses_create_params": {
            "input": [
                {"role": "developer", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt_for(task)},
            ],
            "temperature": 0,
            "max_output_tokens": 1024,
        },
        "verifier_metadata": task,
    }


def write_jsonl(path: Path, tasks: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for task in tasks:
            handle.write(json.dumps(row_for(task), ensure_ascii=False) + "\n")


def main() -> None:
    if len(EXPERIMENTS) != 24:
        raise ValueError("Expected 24 experiments")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    splits = {"train": EXPERIMENTS[:8], "validation": EXPERIMENTS[8:16], "test": EXPERIMENTS[16:]}
    for name, tasks in splits.items():
        write_jsonl(DATA_DIR / f"{name}.jsonl", tasks)
    write_jsonl(DATA_DIR / "example.jsonl", EXPERIMENTS[:2])


if __name__ == "__main__":
    main()
