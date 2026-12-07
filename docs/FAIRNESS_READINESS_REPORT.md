# Fairness Readiness Report

## Scope and status

**Status: NOT MEASURABLE / BLOCKED FOR SUBGROUP EVALUATION.** This report describes data availability and governance prerequisites. It does not claim the model is fair, unbiased, or clinically safe.

The latest experiment uses the existing Derm7pt train/validation partitions (413/203 cases). The verified metadata and annotations contain the five grouped diagnoses and seven dermoscopic concepts, but no skin-tone, race, ethnicity, or Fitzpatrick skin-type label was found. The task-specific report and input metadata do not provide an approved substitute for these protected or appearance-related attributes.

No reviewer-distribution mappings, restricted reviewer packages, ACLs, or post-lock results were inspected or used. No fairness subgroup was inferred from pixels, filenames, or diagnosis. No external fairness dataset was joined or downloaded.

## What can be reported now

- Overall validation performance can be described on the 203-case cohort, subject to the selection and feature-generation caveats in the final implementation report.
- Classwise performance and concept-category support are available in `outputs/research_system_v1/run_20261024T200115_309824Z/validation_report.json`.
- The pipeline reports disagreement, low-confidence, validation-class-weakness, and perturbation review flags. These are model-review signals, not fairness metrics or clinical safety guarantees.
- The validation diagnosis distribution is imbalanced (for example, 100 Nevus and 61 Melanoma cases, versus 7 BCC and 10 SK); aggregate metrics therefore do not establish performance for underrepresented diagnoses.

## What cannot be concluded

Without appropriately collected, consented, and authorized skin-tone subgroup labels and adequate subgroup support, the project cannot estimate:

- sensitivity, specificity, precision, calibration, or error rates by skin tone;
- performance disparities or intersectional effects;
- whether image quality, acquisition source, or dataset composition acts as a proxy for demographic groups;
- fairness or safety in populations outside the Derm7pt cohort.

The sample is small and labels are not patient-level validated. `case_id` coverage is incomplete, so independent patient-level sampling is not established. The validation cohort has also been used for model/checkpoint selection and threshold construction.

## Requirements before a fairness evaluation

1. Obtain written institutional/ethics and dataset-custodian approval for the intended attributes, linkage, storage, and use.
2. Define the target population, protected attributes, lawful/ethical collection method, subgroup definitions, and minimum support before looking at model outcomes.
3. Prefer validated self-reported or governed metadata; never infer skin tone from the image for this audit.
4. Establish patient-level and site/source identifiers where permissible, de-duplicate, and specify a leakage-resistant independent evaluation cohort.
5. Pre-register primary subgroup metrics, confidence intervals, missingness handling, minimum sample thresholds, and multiplicity policy.
6. Report subgroup counts and uncertainty; suppress or aggregate cells where disclosure risk or statistical instability is unacceptable.
7. Have dermatology, ethics, and affected-community reviewers interpret findings before any deployment decision.

## Governance and use restriction

The current artifacts are research-only and not a fairness assessment. Do not distribute reviewer materials or seek prohibited mappings as a workaround. Do not make clinical or equitable-performance claims. Resolve access and approval questions with the appropriate institutional and dataset custodians before collecting or linking any additional data.
