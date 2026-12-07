from __future__ import annotations

import hashlib
import json
import logging
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

try:
    import infer_research_system_v1 as inference
    import run_research_system_v1 as research_system
    from app.ui_components import (
        apply_frontend_theme,
        architecture_flow,
        page_header,
        probability_chart,
        render_sidebar_brand,
        shared_probability_chart,
        system_card,
    )
    from cbm_inference.api import CBMInference
    from independent_auditor.inference import IndependentAuditorInference
    from cross_system_verification.orchestrator import IndependentInferenceOrchestrator
    from cross_system_verification.compatibility import canonical_auditor_class
    from cross_system_verification.verification import verify_orchestrated_result
    from cross_system_verification.assessment import build_unified_assessment
    from cross_system_verification.reporting import (
        append_case_history,
        case_history_record,
        dashboard_statistics,
        load_case_history,
        upsert_case_history,
    )
    from cross_system_verification.cbm_gradcam import cbm_gradcam_overlay
    from app.assessment_state import (
        ACTIVE_ASSESSMENT_KEY,
        append_history,
        new_assessment,
        restore_assessment,
        should_run_inference,
        store_inference_result,
        store_verification,
    )
except ImportError as error:
    st.set_page_config(page_title="Melanoma CBM Research Demo", page_icon="🔬")
    st.error(
        "A required Python dependency is unavailable. Activate the project environment "
        "and install requirements.txt, including the platform-appropriate PyTorch build."
    )
    st.code(str(error))
    st.stop()

LOGGER = logging.getLogger("melanoma_cbm_demo")
REPORT_FILENAME = "validation_report.json"


@st.cache_resource(show_spinner="Loading the selected frozen checkpoints...")
def load_cached_run(
    run_path: str, device_name: str, auditor_checkpoint_path: str
) -> inference.LoadedRun:
    device = research_system.resolve_device(device_name)
    return inference.load_run(
        Path(run_path), device, auditor_checkpoint_path=Path(auditor_checkpoint_path)
    )


def available_auditor_checkpoints() -> list[Path]:
    checkpoints = [research_system.AUDITOR_CHECKPOINT_PATH]
    candidate_root = PROJECT_ROOT / "outputs" / "independent_auditor"
    if candidate_root.is_dir():
        checkpoints.extend(
            sorted(
                (
                    run_dir / "best_efficientnet_b0_validation.pth"
                    for run_dir in candidate_root.iterdir()
                    if run_dir.is_dir()
                    and (run_dir / "best_efficientnet_b0_validation.pth").is_file()
                    and (run_dir / "run_metadata.json").is_file()
                ),
                key=lambda path: path.parent.name,
                reverse=True,
            )
        )
    return checkpoints


def auditor_checkpoint_label(path: Path) -> str:
    if path.resolve() == research_system.AUDITOR_CHECKPOINT_PATH.resolve():
        return "Existing EfficientNet-B0 (default)"
    return f"Phase 16 EfficientNet-B0 candidate — {path.parent.name} (exploratory)"


def available_run_directories() -> list[Path]:
    root = PROJECT_ROOT / "outputs" / "research_system_v1"
    if not root.is_dir():
        return []
    return sorted(
        (
            directory
            for directory in root.iterdir()
            if directory.is_dir()
            and (directory / REPORT_FILENAME).is_file()
            and (directory / "experiment_config.json").is_file()
        ),
        key=lambda path: path.name,
        reverse=True,
    )


def diagnosis_display_names(report: dict) -> dict[str, str]:
    display_names = {
        "image_only_resnet18_baseline": "ResNet-18 baseline",
        "feature_aligned_cbm_v1": "Aligned CBM v1",
        "cross_fitted_fold_ensemble_cbm_v2": "Cross-fitted CBM v2",
        "independent_efficientnet_b0_auditor": "EfficientNet-B0 auditor",
    }
    metrics = report["diagnosis_validation_metrics"]
    if (
        "cross_fitted_fold_ensemble_cbm_v2" not in metrics
        and report.get("protocol", {}).get("training_features_are_in_sample") is False
        and "feature_aligned_cbm_v1" in metrics
    ):
        display_names["feature_aligned_cbm_v1"] = "Cross-fitted CBM v2"
    return display_names


def render_metric_plot(report: dict) -> None:
    import matplotlib.pyplot as plt

    models = report["diagnosis_validation_metrics"]
    display_names = diagnosis_display_names(report)
    selected = [name for name in display_names if name in models]
    figure, axis = plt.subplots(figsize=(9, 4.2))
    x_positions = list(range(len(selected)))
    width = 0.36
    axis.bar(
        [x - width / 2 for x in x_positions],
        [models[name]["accuracy"] for name in selected],
        width,
        label="Accuracy",
        color="#2d6a75",
    )
    axis.bar(
        [x + width / 2 for x in x_positions],
        [models[name]["macro_f1"] for name in selected],
        width,
        label="Macro-F1",
        color="#ef9a62",
    )
    axis.set_xticks(x_positions, [display_names[name] for name in selected])
    axis.set_ylim(0, 1)
    axis.set_ylabel("Validation score")
    axis.set_title("Same-cohort validation comparison")
    axis.grid(axis="y", alpha=0.2)
    axis.legend(frameon=False, ncols=2)
    figure.tight_layout()
    st.pyplot(figure, clear_figure=True)
    plt.close(figure)


def render_confusion_matrices(report: dict) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    models = report["diagnosis_validation_metrics"]
    display_names = diagnosis_display_names(report)
    selected = [name for name in display_names if name in models]
    figure, axes = plt.subplots(1, len(selected), figsize=(5 * len(selected), 4.6))
    if len(selected) == 1:
        axes = [axes]
    for axis, model_name in zip(axes, selected):
        metrics = models[model_name]
        matrix = np.asarray(metrics["confusion_matrix"], dtype=int)
        class_names = metrics["confusion_matrix_order"]
        image = axis.imshow(matrix, cmap="Blues")
        axis.set_title(display_names[model_name])
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("True class")
        axis.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
        axis.set_yticks(range(len(class_names)), class_names)
        midpoint = matrix.max() / 2 if matrix.size else 0
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                axis.text(
                    column,
                    row,
                    str(matrix[row, column]),
                    ha="center",
                    va="center",
                    color="white" if matrix[row, column] > midpoint else "#18343b",
                    fontsize=8,
                )
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.suptitle("Validation confusion matrices (rows: true, columns: predicted)")
    figure.tight_layout()
    st.pyplot(figure, clear_figure=True)
    plt.close(figure)


def render_disagreement_error_analysis(run_dir: Path) -> None:
    records_path = run_dir / "validation_audit_records.json"
    if not records_path.is_file():
        st.warning(
            "Per-case labelled validation audit records are unavailable; "
            "disagreement error-detection statistics cannot be computed."
        )
        return
    try:
        records = json.loads(records_path.read_text(encoding="utf-8"))
        class_to_id = {
            name: index for index, name in enumerate(research_system.CLASS_NAMES)
        }
        true_labels = [class_to_id[row["true_diagnosis"]] for row in records]
        cbm_predictions = [
            class_to_id[row["cbm"]["predicted_class"]] for row in records
        ]
        auditor_predictions = [
            class_to_id[row["independent_auditor"]["predicted_class"]]
            for row in records
        ]
        review_flag_codes = {
            "model_disagreement",
            "low_cbm_confidence",
            "low_auditor_confidence",
            "low_concept_confidence",
        }
        review_flags = [
            any(flag["code"] in review_flag_codes for flag in row.get("flags", []))
            for row in records
        ]
        metrics = research_system.summarize_disagreement_detection(
            true_labels,
            cbm_predictions,
            auditor_predictions,
            review_flags=review_flags,
        )
    except (OSError, json.JSONDecodeError, KeyError, ValueError) as error:
        LOGGER.exception("Could not summarize disagreement validation records in %s", run_dir)
        st.error(f"Could not calculate disagreement error statistics: {error}")
        return

    st.markdown("#### Does disagreement identify CBM errors?")
    st.caption(
        "Computed against labelled validation diagnoses, not from model agreement alone. "
        "These results are descriptive and selection-conditioned."
    )
    columns = st.columns(4)
    columns[0].metric(
        "CBM error rate when models agree",
        f"{metrics['cbm_error_rate_when_models_agree']:.1%}"
        if metrics["cbm_error_rate_when_models_agree"] is not None
        else "N/A",
    )
    columns[1].metric(
        "CBM error rate when models disagree",
        f"{metrics['cbm_error_rate_when_models_disagree']:.1%}"
        if metrics["cbm_error_rate_when_models_disagree"] is not None
        else "N/A",
    )
    columns[2].metric(
        "CBM errors flagged by disagreement",
        f"{metrics['cbm_error_detection_sensitivity_of_disagreement']:.1%}"
        if metrics["cbm_error_detection_sensitivity_of_disagreement"] is not None
        else "N/A",
    )
    columns[3].metric(
        "Disagreement flags that were CBM errors",
        f"{metrics['cbm_error_precision_among_disagreements']:.1%}"
        if metrics["cbm_error_precision_among_disagreements"] is not None
        else "N/A",
    )
    st.caption(
        f"Disagreement referred {metrics['disagreement_referral_coverage']:.1%} of cases; "
        f"among agreement cases, the remaining CBM error rate was "
        f"{metrics['remaining_cbm_error_rate_when_models_agree']:.1%}."
    )
    st.markdown("**Combined review flags**")
    review_columns = st.columns(4)
    review_columns[0].metric("Cases referred", metrics["review_flagged_case_count"])
    review_columns[1].metric("Referral coverage", f"{metrics['review_flag_coverage']:.1%}")
    review_columns[2].metric(
        "CBM errors captured",
        f"{metrics['cbm_errors_captured_by_review_flags']:.1%}"
        if metrics["cbm_errors_captured_by_review_flags"] is not None
        else "N/A",
    )
    review_columns[3].metric(
        "Error rate among unflagged",
        f"{metrics['remaining_cbm_error_rate_when_unflagged']:.1%}"
        if metrics["remaining_cbm_error_rate_when_unflagged"] is not None
        else "N/A",
    )
    st.caption(
        "Combined review flag = disagreement or existing low-CBM, low-auditor, or "
        "low-concept-confidence flag. The rules are heuristic and validation-conditioned."
    )
    st.warning(
        "The auditor is not a validated error detector. These selected-validation "
        "associations do not show that the auditor knows which model is correct."
    )


def auditor_joint_correctness(run_dir: Path, audit: dict) -> tuple[int, int]:
    both_correct = audit.get("cbm_and_auditor_both_correct_count")
    both_wrong = audit.get("cbm_and_auditor_both_wrong_count")
    if both_correct is not None and both_wrong is not None:
        return int(both_correct), int(both_wrong)

    records_path = run_dir / "validation_audit_records.json"
    records = json.loads(records_path.read_text(encoding="utf-8"))
    computed_correct = sum(
        bool(record["agreement"]["cbm_correct"])
        and bool(record["agreement"]["auditor_correct"])
        for record in records
    )
    computed_wrong = sum(
        not bool(record["agreement"]["cbm_correct"])
        and not bool(record["agreement"]["auditor_correct"])
        for record in records
    )
    if both_correct is not None and int(both_correct) != computed_correct:
        raise ValueError("Saved CBM/auditor joint-correct count disagrees with case records.")
    if both_wrong is not None and int(both_wrong) != computed_wrong:
        raise ValueError("Saved CBM/auditor joint-error count disagrees with case records.")
    return computed_correct, computed_wrong


def render_evaluation_dashboard(run_dirs: list[Path]) -> None:
    st.subheader("Saved evaluation dashboard")
    st.caption(
        "Loads existing JSON reports only. No training or evaluation runs are started from this view."
    )
    if not run_dirs:
        st.error(
            "No versioned validation reports were found. Run the documented research "
            "experiment first or restore its outputs/research_system_v1 run directory."
        )
        return
    selected = st.selectbox(
        "Saved validation run",
        run_dirs,
        format_func=lambda path: path.name,
        key="evaluation_run",
    )
    try:
        report = json.loads((selected / REPORT_FILENAME).read_text(encoding="utf-8"))
        config = json.loads(
            (selected / "experiment_config.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as error:
        LOGGER.exception("Could not load saved evaluation report from %s", selected)
        st.error(f"Could not load the saved report: {error}")
        return

    protocol = report["protocol"]
    st.info(
        f"**Data split:** training ({protocol['train_cases']} cases) was used for fitting; "
        f"validation ({protocol['validation_cases']} cases) is shown below. "
        "No test metrics are loaded here. Historical test exposure is unknown."
    )
    if protocol.get("test_data_accessed"):
        st.error("This report does not satisfy the train/validation-only dashboard boundary.")
        return
    if report["protocol"].get("training_features_are_in_sample") is False:
        st.caption(
            "Validation results are exploratory and selection-conditioned. The CBM head "
            "uses case-grouped out-of-fold concept features; deployment uses the saved fold "
            "models as an ensemble, so fold variation and cohort shift remain limitations."
        )
    else:
        st.caption(
            "Validation results are exploratory and selection-conditioned. The CBM training "
            "features are in-sample concept predictions, not OOF."
        )

    diagnosis_metrics = report["diagnosis_validation_metrics"]
    display_names = diagnosis_display_names(report)
    metric_rows = []
    for key, name in display_names.items():
        if key not in diagnosis_metrics:
            continue
        metrics = diagnosis_metrics[key]
        melanoma = metrics["melanoma_one_vs_rest"]
        metric_rows.append(
            {
                "Model": name,
                "Cases": metrics["sample_count"],
                "Accuracy": metrics["accuracy"],
                "Macro-F1": metrics["macro_f1"],
                "Melanoma recall": melanoma["sensitivity_recall"],
                "Melanoma specificity": melanoma["specificity"],
                "Multiclass Brier": metrics["multiclass_brier_score"],
                "ECE (15 bins)": metrics["expected_calibration_error_15_bins"],
            }
        )
    st.markdown("#### Validation comparison")
    st.dataframe(metric_rows, use_container_width=True, hide_index=True)
    render_metric_plot(report)
    render_confusion_matrices(report)

    st.markdown("#### Seven-concept validation results")
    concept_metrics = report["concept_validation_metrics"]
    concept_rows = [
        {
            "Concept": concept.replace("_", " ").title(),
            "Cases": metrics["sample_count"],
            "Missing labels": metrics["missing_label_count"],
            "Accuracy": metrics["accuracy"],
            "Macro-F1": metrics["macro_f1"],
            "Category support": json.dumps(metrics["category_support"], ensure_ascii=False),
        }
        for concept, metrics in concept_metrics.items()
    ]
    st.dataframe(concept_rows, use_container_width=True, hide_index=True)
    selected_concept = st.selectbox(
        "Concept confusion matrix",
        list(concept_metrics),
        format_func=lambda name: name.replace("_", " ").title(),
        key="concept_matrix",
    )
    concept_result = concept_metrics[selected_concept]
    import matplotlib.pyplot as plt
    import numpy as np

    matrix = np.asarray(concept_result["confusion_matrix"], dtype=int)
    categories = concept_result["confusion_matrix_order"]
    figure, axis = plt.subplots(figsize=(5.5, 4.2))
    image = axis.imshow(matrix, cmap="Purples")
    axis.set_title(f"{selected_concept.replace('_', ' ').title()} — validation")
    axis.set_xlabel("Predicted category")
    axis.set_ylabel("Annotated category")
    axis.set_xticks(range(len(categories)), categories, rotation=30, ha="right")
    axis.set_yticks(range(len(categories)), categories)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center")
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    st.pyplot(figure, clear_figure=True)
    plt.close(figure)

    st.markdown("#### Auditor comparison and reliability references")
    audit = report["auditor_comparison"]
    try:
        both_correct, both_wrong = auditor_joint_correctness(selected, audit)
    except (OSError, json.JSONDecodeError, KeyError, ValueError) as error:
        LOGGER.exception("Could not verify joint auditor outcomes for %s", selected)
        st.error(f"Could not verify saved auditor outcomes: {error}")
        return
    columns = st.columns(3)
    columns[0].metric(
        "CBM–auditor agreement",
        f"{audit['cbm_auditor_agreement_rate']:.1%}",
        f"{audit['cbm_auditor_disagreement_count']} disagreements / {audit['validation_case_count']} cases",
    )
    columns[1].metric("Both models correct", both_correct)
    columns[2].metric("Both models incorrect", both_wrong)
    st.json(
        {
            "Auditor melanoma validation metrics": diagnosis_metrics[
                "independent_efficientnet_b0_auditor"
            ]["melanoma_one_vs_rest"],
            "Validation class-recall warnings (threshold 0.50)": audit[
                "validation_class_recall_below_0_50"
            ],
            "Bootstrap intervals": {
                key: diagnosis_metrics[key]["bootstrap_95_percent_ci"]
                for key in display_names
                if key in diagnosis_metrics
            },
            "Frozen checkpoints": config["checkpoints"],
        },
        expanded=False,
    )
    render_disagreement_error_analysis(selected)


def _render_legacy_demo(run_dirs: list[Path]) -> None:
    st.subheader("Single-image research demonstration")
    st.warning(
        "Research prototype only — model estimates are not a diagnosis, medical advice, "
        "or a substitute for evaluation by a qualified dermatologist."
    )
    if not run_dirs:
        st.error(
            "No saved versioned run is available. Create a research-system run and preserve "
            "its config, report, diagnosis head, feature archive, and frozen model checkpoints."
        )
        return

    sidebar, workspace = st.columns([1, 2.2], gap="large")
    with sidebar:
        selected_run = st.selectbox(
            "Model run",
            run_dirs,
            format_func=lambda path: path.name,
            key="demo_run",
        )
        available_devices = ["cpu"]
        try:
            import torch

            if torch.cuda.is_available():
                available_devices.insert(0, "cuda")
        except ImportError:
            pass
        device_name = st.selectbox(
            "Inference device",
            available_devices,
            help="CPU is the portable default; CUDA appears only when available.",
        )
        auditor_checkpoint = st.selectbox(
            "Independent auditor checkpoint",
            available_auditor_checkpoints(),
            format_func=auditor_checkpoint_label,
            help=(
                "The existing validation-selected checkpoint remains the default. "
                "Alternative versioned candidates are explicitly selectable."
            ),
        )
        if auditor_checkpoint.resolve() != research_system.AUDITOR_CHECKPOINT_PATH.resolve():
            st.caption(
                "Alternate auditor selected. Its original-checkpoint confidence, "
                "class-weakness, and perturbation thresholds are not applied."
            )
        uploaded = None
        dermoscopic_confirmed = st.checkbox(
            "I confirm this is a dermoscopic image",
            value=False,
            help=(
                "Clinical photographs are unsupported. This model was trained and "
                "evaluated using dermoscopic images."
            ),
        )
        run_button = st.button(
            "Run local research inference",
            type="primary",
            disabled=uploaded is None or not dermoscopic_confirmed,
            use_container_width=True,
        )
        st.caption("The uploaded image remains on this machine and is not sent to a service.")

    with workspace:
        if uploaded is None:
            st.info("Upload a local dermoscopic image to see preprocessing and predictions.")
            return
        image_bytes = uploaded.getvalue()
        image_digest = hashlib.sha256(image_bytes).hexdigest()
        try:
            image, image_status = inference.decode_image_upload(
                uploaded.name, image_bytes
            )
        except ValueError as error:
            LOGGER.warning("Rejected image upload %s: %s", uploaded.name, error)
            st.error(str(error))
            return

        image_status["modality"] = (
            "dermoscopic" if dermoscopic_confirmed else "unspecified"
        )
        image_status["sha256"] = image_digest
        st.image(image, caption="Original uploaded image (displayed locally)", use_container_width=True)
        st.success(
            f"Validated {image_status['format']} image, {image_status['original_size'][0]} × "
            f"{image_status['original_size'][1]} pixels. Inference preprocessing: RGB, "
            f"resize to 224 × 224, ImageNet normalization."
        )
        if not dermoscopic_confirmed:
            st.warning(
                "Confirm the image is dermoscopic to enable inference. "
                "Clinical photographs are not supported by this model."
            )
        if run_button:
            try:
                loaded = load_cached_run(
                    str(selected_run.resolve()),
                    device_name,
                    str(auditor_checkpoint.resolve()),
                )
                device = research_system.resolve_device(device_name)
                with st.spinner("Running the concept model, CBM, auditor and audit checks..."):
                    result, gradcam = inference.run_image_inference(
                        image,
                        loaded,
                        device,
                        image_status=image_status,
                        include_gradcam=True,
                    )
                st.session_state["demo_result"] = {
                    "digest": image_digest,
                    "run": str(selected_run.resolve()),
                    "result": result,
                    "gradcam": gradcam,
                }
            except (FileNotFoundError, ValueError, RuntimeError, OSError) as error:
                LOGGER.exception("Local research inference failed for run %s", selected_run)
                st.error(
                    "Inference could not complete. Check that the required checkpoints and "
                    f"versioned-run artifacts are present and compatible. Details: {error}"
                )
                return

        saved = st.session_state.get("demo_result")
        if not saved or saved["digest"] != image_digest or saved["run"] != str(selected_run.resolve()):
            return
        result = saved["result"]
        st.markdown("#### Primary result — Concept Bottleneck Model")
        primary = result["primary_result"]
        st.metric(
            "Predicted five-class diagnosis",
            primary["predicted_class"],
            f"top-class probability {primary['probability']:.1%}",
        )
        st.caption(
            f"Predictive entropy: {primary['entropy_nats']:.4f} nats. "
            "Softmax probability is not a calibrated clinical risk estimate."
        )
        probability_chart(result["cbm"]["probabilities"], "CBM five-class probabilities", "#0B6E69")
        audit = result["audit_comparison"]
        status_label = audit["status"]
        if status_label == "DISAGREEMENT":
            st.error(
                "DISAGREEMENT — the independent auditor predicts a different class. "
                "Human review is recommended; this does not establish which prediction is correct."
            )
        elif status_label == "LOW_CONFIDENCE":
            st.warning(
                "LOW_CONFIDENCE — one or more heuristic confidence flags were raised. "
                "These are not validated medical thresholds."
            )
        else:
            st.info(
                "AGREEMENT — primary and auditor predictions agree. "
                "Agreement does not guarantee correctness."
            )

        st.markdown("#### Seven concept evidence outputs")
        concept_columns = st.columns(2)
        for index, (concept, output) in enumerate(result["concept_predictions"].items()):
            with concept_columns[index % 2]:
                with st.container(border=True):
                    st.markdown(f"**{concept.replace('_', ' ').title()}**")
                    st.caption(
                        f"Predicted category: **{output['predicted_label']}** · "
                        f"max probability {output['max_probability']:.1%} · "
                        f"{output['confidence_status'].replace('_', ' ').lower()} · "
                        f"training support {output['training_support_for_predicted_category']}"
                    )
                    probability_chart(output["probabilities"], "Concept probability", "#7C67A6")

        st.markdown("#### Concept intervention sensitivity")
        st.caption(
            "The diagnosis head is nonlinear (Linear → ReLU → Dropout → Linear), so "
            "additive per-concept logit contributions are not reported. This table shows "
            "only the change after replacing one concept-probability block with a uniform "
            "or training-label-prior distribution. It is model sensitivity, not causal or "
            "clinical evidence."
        )
        intervention_rows = []
        for concept, replacements in result["concept_intervention_sensitivity"].items():
            for replacement, effect in replacements.items():
                intervention_rows.append(
                    {
                        "Concept": concept.replace("_", " ").title(),
                        "Replacement": replacement.replace("_", " ").title(),
                        "Primary-class probability after": effect[
                            "primary_class_probability_after"
                        ],
                        "Change from primary result": effect[
                            "primary_class_probability_change"
                        ],
                        "Maximum absolute class-probability change": effect[
                            "maximum_absolute_class_probability_change"
                        ],
                        "New top class": effect["predicted_class_after"],
                    }
                )
        intervention_rows.sort(
            key=lambda row: abs(row["Change from primary result"]),
            reverse=True,
        )
        st.dataframe(intervention_rows, use_container_width=True, hide_index=True)

        st.markdown("#### Independent verification and technical comparison")
        with st.expander("EfficientNet-B0 auditor and ResNet-18 baseline"):
            st.markdown(
                f"**Independent auditor:** {result['independent_auditor']['predicted_class']} "
                f"({result['independent_auditor']['probabilities'][result['independent_auditor']['predicted_class']]:.1%})"
            )
            probability_chart(result["independent_auditor"]["probabilities"], "Auditor seven-class probabilities", "#7C67A6")
            st.markdown(
                f"**ResNet-18 baseline comparator:** "
                f"{result['baseline_comparator']['predicted_class']} "
                f"({result['baseline_comparator']['probabilities'][result['baseline_comparator']['predicted_class']]:.1%})"
            )
            st.bar_chart(result["baseline_comparator"]["probabilities"], height=170)
            st.json(audit, expanded=False)
            st.json(result["model_artifacts"], expanded=False)
            st.caption(
                "The auditor is an independent classifier, not ground truth or a "
                "validated error detector; the baseline is a secondary comparator."
            )

        st.markdown("#### Final model-generated conclusion")
        st.write(
            f"The primary CBM predicts **{primary['predicted_class']}** "
            f"(probability {primary['probability']:.1%}). The seven concept outputs and "
            f"their intervention sensitivities are shown above. The independent auditor "
            f"predicts **{result['independent_auditor']['predicted_class']}**; status: "
            f"**{status_label}**. These model outputs do not establish a ground-truth "
            "diagnosis."
        )
        st.caption(
            f"Image modality: {result['input'].get('modality', 'unspecified')}. "
            "This demonstration image has no attached ground-truth label; none is inferred."
        )

        if saved["gradcam"]:
            st.markdown("#### Grad-CAM sensitivity view")
            st.image(
                saved["gradcam"],
                caption="CBM diagnosis-target sensitivity map; not a lesion segmentation or clinical explanation.",
                use_container_width=True,
            )

        st.markdown("#### Reliability and audit flags")
        flags = result["flags"]
        if flags:
            for flag in flags:
                st.warning(f"{flag['code'].replace('_', ' ').title()}: {flag.get('reason', flag.get('concept', flag.get('class', 'Review flag')))}")
        else:
            st.info("No configured review flag was raised. This does not establish reliability or safety.")
        st.json(
            {
                "Maximum perturbation probability changes": result[
                    "stability_max_probability_change"
                ],
                "Limitations": result["limitations"],
            },
            expanded=False,
        )
        st.download_button(
            "Download this audit record (JSON)",
            data=json.dumps(result, indent=2),
            file_name="research_image_audit.json",
            mime="application/json",
        )


def _navigate_to_image_analysis() -> None:
    st.session_state["phase5_navigation"] = "Image Analysis"


def _restore_history_item(record: dict) -> None:
    restore_assessment(st.session_state, record)
    st.session_state["phase5_navigation"] = "Cross-System Verification"


def _display_model_results(result: dict) -> None:
    cbm_column, auditor_column = st.columns(2)
    with cbm_column:
        st.markdown("#### Concept Bottleneck Model")
        if result.get("cbm", {}).get("status") == "success":
            prediction = result["cbm"]["prediction"]
            diagnosis = prediction["diagnosis"]
            st.metric("Predicted diagnosis", diagnosis["predicted_class"])
            probability_chart(diagnosis["probabilities"], "CBM probabilities", "#0B6E69")
            st.markdown("Seven concept outputs")
            for name, output in prediction.get("concepts", {}).items():
                st.write(
                    f"**{name.replace('_', ' ').title()}:** "
                    f"{output['predicted_class']} ({output['confidence']:.1%})"
                )
            st.caption(
                f"19-dimensional bottleneck: "
                f"{len(prediction.get('concept_probability_vector', []))} values"
            )
        else:
            st.error(result.get("cbm", {}).get("error", "CBM inference did not complete."))
    with auditor_column:
        st.markdown("#### Independent Visual Auditor")
        if result.get("auditor", {}).get("status") == "success":
            prediction = result["auditor"]["prediction"]
            raw_class = prediction["predicted_class"]
            canonical_class = canonical_auditor_class(raw_class)
            st.metric("Predicted diagnosis", canonical_class or raw_class)
            if canonical_class and canonical_class != raw_class:
                st.caption(f"Raw model label: {raw_class}")
            probability_chart(
                prediction["class_probabilities"],
                "Auditor probabilities",
                "#7C67A6",
            )
        else:
            st.error(
                result.get("auditor", {}).get(
                    "error", "Visual Auditor inference did not complete."
                )
            )


def render_demo(run_dirs: list[Path] | None = None) -> None:
    del run_dirs
    st.subheader("Single-image research analysis")
    st.warning(
        "Research prototype only — model estimates are not a diagnosis, medical advice, "
        "or a substitute for evaluation by a qualified dermatologist."
    )
    generation = st.session_state.get("image_upload_generation", 0)
    uploaded = st.file_uploader(
        "Choose a dermoscopic image",
        type=["jpg", "jpeg", "png", "webp"],
        key=f"image_analysis_upload_{generation}",
        help="Accepted formats: JPEG, PNG, WebP. Maximum 20 MB and 40 megapixels.",
    )
    dermoscopic_confirmed = st.checkbox(
        "I confirm this is a dermoscopic image",
        value=False,
        key="image_analysis_dermoscopic_confirmed",
        help="Clinical photographs are unsupported. This model was trained using dermoscopic images.",
    )
    active = st.session_state.get(ACTIVE_ASSESSMENT_KEY)
    if uploaded is not None:
        image_bytes = uploaded.getvalue()
        image_digest = hashlib.sha256(image_bytes).hexdigest()
        if active and (
            active.get("image_id") != image_digest
            or active.get("image_metadata", {}).get("filename") != uploaded.name
        ):
            st.session_state.pop(ACTIVE_ASSESSMENT_KEY, None)
            active = None
        try:
            image, image_metadata = inference.decode_image_upload(
                uploaded.name, image_bytes
            )
        except ValueError as error:
            LOGGER.warning("Rejected image upload %s: %s", uploaded.name, error)
            st.error(str(error))
            return
        image_metadata["filename"] = uploaded.name
        image_metadata["sha256"] = image_digest
        image_metadata["modality"] = (
            "dermoscopic" if dermoscopic_confirmed else "unspecified"
        )
        if not active or active.get("image_id") != image_digest:
            active = new_assessment(image_digest, image_bytes, image_metadata)
            st.session_state[ACTIVE_ASSESSMENT_KEY] = active
        else:
            active["image_bytes"] = image_bytes
            active["image_metadata"] = image_metadata
            st.session_state[ACTIVE_ASSESSMENT_KEY] = active
    elif active and active.get("image_bytes"):
        image_bytes = active["image_bytes"]
        image_metadata = active.get("image_metadata", {})
        image, _ = inference.decode_image_upload(
            image_metadata.get("filename", "assessment.png"), image_bytes
        )
        image_digest = active["image_id"]
    else:
        image_bytes = None
        image_metadata = {}
        image = None
        image_digest = None

    active = st.session_state.get(ACTIVE_ASSESSMENT_KEY)
    if active and image is not None:
        st.image(image, caption="Original uploaded image (displayed locally)", use_container_width=True)
        metadata = active.get("image_metadata", image_metadata)
        st.caption(
            f"{metadata.get('filename', 'Saved image')} · "
            f"{metadata.get('original_size', ['?', '?'])[0]} × "
            f"{metadata.get('original_size', ['?', '?'])[1]} · SHA-256 "
            f"{active['image_id'][:16]}…"
        )
        if not dermoscopic_confirmed and active.get("execution", {}).get("status") in {
            "pending",
            "not_started",
        }:
            st.warning("Confirm the image is dermoscopic before running inference.")
        can_run = (
            image_bytes is not None
            and dermoscopic_confirmed
            and should_run_inference(active, active["image_id"])
        )
        if st.button(
            "Run independent analysis",
            type="primary",
            disabled=not can_run,
            key="run_shared_assessment",
        ):
            active["image_metadata"]["modality"] = "dermoscopic"
            active["execution"] = {"status": "running"}
            st.session_state[ACTIVE_ASSESSMENT_KEY] = active
            try:
                device_name = "cuda" if st.session_state.get("phase4_cuda", False) else "cpu"
                cbm, auditor = load_phase4_models(device_name)
                orchestrator = IndependentInferenceOrchestrator(cbm, auditor)
                with st.spinner("Running the independent CBM and Visual Auditor..."):
                    result = orchestrator.run(
                        image_bytes,
                        image_id=active["image_id"],
                        filename=active["image_metadata"].get("filename"),
                    )
                active = store_inference_result(
                    st.session_state,
                    active["image_id"],
                    result,
                )
                append_history(st.session_state, active)
            except (FileNotFoundError, RuntimeError, ValueError, OSError) as error:
                LOGGER.exception("Independent inference failed for image %s", active["image_id"])
                active["execution"] = {
                    "status": "failed",
                    "error": str(error),
                }
                st.session_state[ACTIVE_ASSESSMENT_KEY] = active
                st.error(f"Image analysis could not complete: {error}")
                return

    active = st.session_state.get(ACTIVE_ASSESSMENT_KEY)
    if active and active.get("execution", {}).get("status") not in {
        "pending",
        "not_started",
        "running",
    }:
        _display_model_results(active)
        if active.get("execution", {}).get("status") in {
            "both_success",
            "partial_success",
            "both_failed",
        }:
            st.info(
                "Model outputs are retained for Cross-System Verification. "
                "Navigating between sections does not rerun inference."
            )
        if active.get("explanations", {}).get("cbm") or active.get(
            "explanations", {}
        ).get("auditor"):
            st.markdown("#### Explainability outputs")
            explanation_columns = st.columns(2)
            for column, system in zip(explanation_columns, ("cbm", "auditor")):
                explanation = active["explanations"].get(system)
                if explanation:
                    image_path = explanation.get("overlay_path")
                    if image_path and Path(image_path).is_file():
                        column.image(
                            image_path,
                            caption=f"{system.upper()} Grad-CAM sensitivity",
                            use_container_width=True,
                        )
        if active.get("image_bytes") and not any(
            active.get("explanations", {}).values()
        ) and active.get("execution", {}).get("status") in {
            "both_success",
            "partial_success",
        }:
            if st.button("Generate Grad-CAM visualizations", key="generate_shared_gradcam"):
                try:
                    device_name = "cuda" if st.session_state.get("phase4_cuda", False) else "cpu"
                    cbm, auditor = load_phase4_models(device_name)
                    explain_dir = (
                        PROJECT_ROOT
                        / "outputs"
                        / "phase4"
                        / "explainability"
                        / active["image_id"][:16]
                    )
                    explain_dir.mkdir(parents=True, exist_ok=True)
                    cbm_png, cbm_metadata = cbm_gradcam_overlay(cbm, active["image_bytes"])
                    cbm_path = explain_dir / "cbm_gradcam.png"
                    cbm_path.write_bytes(cbm_png)
                    auditor_result = auditor.explain(
                        active["image_bytes"], explain_dir / "auditor"
                    )
                    active["explanations"] = {
                        "cbm": {
                            "overlay_path": str(cbm_path),
                            "metadata": cbm_metadata,
                        },
                        "auditor": auditor_result,
                    }
                    st.session_state[ACTIVE_ASSESSMENT_KEY] = active
                    st.rerun()
                except (FileNotFoundError, RuntimeError, ValueError, OSError) as error:
                    st.error(f"Could not generate explainability images: {error}")
        if active.get("cbm", {}).get("status") == "success" and active.get(
            "auditor", {}
        ).get("status") == "success":
            if active.get("verification") is None and st.button(
                "Verify existing model outputs",
                key="verify_shared_assessment",
            ):
                verification = verify_orchestrated_result(active)
                assessment = build_unified_assessment(active, verification)
                active = store_verification(
                    st.session_state,
                    active["image_id"],
                    verification,
                    assessment,
                )
                append_history(st.session_state, active)
                history_path = PROJECT_ROOT / "outputs" / "phase4" / "case_history.json"
                upsert_case_history(history_path, case_history_record(active))
                st.rerun()
        if st.button("Start a new image assessment", key="start_new_image_assessment"):
            st.session_state.pop(ACTIVE_ASSESSMENT_KEY, None)
            st.session_state["image_upload_generation"] = generation + 1
            st.rerun()
    elif active and active.get("execution", {}).get("status") == "pending":
        st.info("Confirm the dermoscopic image above, then run independent analysis.")
    elif active and active.get("image_bytes") is None:
        st.info(
            "This restored assessment contains saved results but not the original image. "
            "Inference and verification remain available from the saved outputs."
        )
        _display_model_results(active)


@st.cache_resource
def load_phase4_models(device_name: str):
    cbm = CBMInference(device=device_name)
    auditor_checkpoint = (
        PROJECT_ROOT
        / "outputs"
        / "independent_auditor_phase3"
        / "efficientnet_b0_20261122T132840Z_seed43"
        / "best_checkpoint.pth"
    )
    auditor = IndependentAuditorInference(auditor_checkpoint, device=device_name)
    return cbm, auditor


def _render_legacy_phase4_verification() -> None:
    st.subheader("Independent cross-system verification")
    st.warning(
        "Research prototype only. Agreement is not correctness, disagreement is not a "
        "ground-truth finding, and the predictions are not clinically validated."
    )
    device_name = "cuda" if st.session_state.get("phase4_cuda", False) else "cpu"
    st.session_state["phase4_cuda"] = st.checkbox(
        "Use CUDA when available",
        value=st.session_state.get("phase4_cuda", False),
        key="phase4_cuda_checkbox",
    )
    if st.session_state["phase4_cuda"] and not __import__("torch").cuda.is_available():
        st.warning("CUDA is unavailable; the checkpoint will use CPU.")
        device_name = "cpu"
    uploaded = None
    if uploaded is None:
        st.info("Upload an image to run both frozen models independently.")
        history = st.session_state.setdefault("phase4_history", [])
        if history:
            st.json(dashboard_statistics(history), expanded=False)
        return
    image = inference.decode_image_upload(uploaded.name, uploaded.getvalue())[0]
    st.image(image, caption="Original image", use_container_width=True)
    if st.button("Run independent verification", type="primary", key="phase4_run"):
        try:
            cbm, auditor = load_phase4_models(device_name)
            orchestrator = IndependentInferenceOrchestrator(cbm, auditor)
            result = orchestrator.run(
                image,
                image_id=hashlib.sha256(uploaded.getvalue()).hexdigest(),
            )
            result["verification"] = verify_orchestrated_result(result)
            result["assessment"] = build_unified_assessment(
                result,
                result["verification"],
            )
            history = st.session_state.setdefault("phase4_history", [])
            history.append(result)
            append_case_history(
                PROJECT_ROOT / "outputs" / "phase4" / "case_history.json",
                case_history_record(result),
            )
            st.session_state["phase4_last_result"] = result
        except (FileNotFoundError, RuntimeError, ValueError, OSError) as error:
            st.error(f"Cross-system verification could not initialize: {error}")
            return

    result = st.session_state.get("phase4_last_result")
    if not result:
        return
    verification = result["verification"]
    if verification["status"] == "agreement":
        st.success(verification["narrative"])
    elif verification["status"] == "disagreement":
        st.error(verification["narrative"])
    elif verification["status"] == "taxonomy_mismatch":
        st.warning(verification["narrative"])
    elif verification["status"] == "uncertain":
        st.warning(verification["narrative"])
    else:
        st.warning(verification["narrative"])

    cbm_column, auditor_column, verification_column = st.columns(3)
    with cbm_column:
        st.markdown("#### CBM")
        if result["cbm"]["status"] == "success":
            diagnosis = result["cbm"]["prediction"]["diagnosis"]
            st.metric("Predicted diagnosis", diagnosis["predicted_class"])
            probability_chart(diagnosis["probabilities"], "CBM probabilities", "#0B6E69")
            st.markdown("Seven concept probabilities")
            for concept, output in result["cbm"]["prediction"]["concepts"].items():
                st.write(f"**{concept.replace('_', ' ').title()}:** {output['predicted_class']} ({output['confidence']:.1%})")
        else:
            st.error(result["cbm"].get("error", "CBM inference failed"))
    with auditor_column:
        st.markdown("#### Independent auditor")
        if result["auditor"]["status"] == "success":
            auditor = result["auditor"]["prediction"]
            st.metric("Predicted diagnosis", auditor["predicted_class"])
            probability_chart(auditor["class_probabilities"], "Auditor probabilities", "#7C67A6")
        else:
            st.error(result["auditor"].get("error", "Auditor inference failed"))
    with verification_column:
        st.markdown("#### Verification")
        st.metric("Status", verification["status"].replace("_", " ").title())
        if verification["probability_comparison"]:
            comparison = verification["probability_comparison"]
            shared_probability_chart(
                comparison["cbm_conditional"],
                comparison["auditor_conditional"],
            )
            st.json(verification["probability_comparison"], expanded=False)
        st.json(
            {
                "CBM confidence": verification["cbm_confidence"],
                "Auditor confidence": verification["auditor_confidence"],
                "Confidence difference": verification["confidence_difference"],
            },
            expanded=False,
        )

    with st.expander("Explain both visualizations"):
        if st.button("Generate Grad-CAM images", key="phase4_generate_gradcam"):
            try:
                cbm, auditor = load_phase4_models(device_name)
                cbm_png, cbm_meta = cbm_gradcam_overlay(cbm, image)
                explain_dir = (
                    PROJECT_ROOT
                    / "outputs"
                    / "phase4"
                    / "explainability"
                    / str(result["image_id"])[:16]
                )
                explain_dir.mkdir(parents=True, exist_ok=True)
                (explain_dir / "cbm_gradcam.png").write_bytes(cbm_png)
                auditor_explanation = auditor.explain(
                    image,
                    explain_dir / "auditor",
                )
                heatmap_columns = st.columns(3)
                heatmap_columns[0].image(
                    image,
                    caption="Original dermoscopic image",
                    use_container_width=True,
                )
                heatmap_columns[1].image(
                    cbm_png,
                    caption="CBM diagnosis-target sensitivity",
                    use_container_width=True,
                )
                heatmap_columns[2].image(
                    auditor_explanation["overlay_path"],
                    caption="Auditor target sensitivity",
                    use_container_width=True,
                )
                st.caption(
                    "Grad-CAM highlights model sensitivity. It is not lesion segmentation "
                    "or proof of causal clinical reasoning."
                )
            except (FileNotFoundError, RuntimeError, ValueError, OSError) as error:
                st.error(f"Could not generate explainability images: {error}")

    history = st.session_state.setdefault("phase4_history", [])
    if history:
        st.markdown("#### Analysis history")
        filter_text = st.text_input(
            "Search by case ID or status",
            key="phase4_history_search",
        )
        status_filter = st.selectbox(
            "Filter verification status",
            ["All", "agreement", "disagreement", "taxonomy_mismatch", "uncertain", "incomplete", "verification_unavailable"],
            key="phase4_history_status",
        )
        filtered = []
        for item in history:
            item_status = (item.get("verification") or {}).get("status", "")
            searchable = f"{item.get('image_id', '')} {item_status}".lower()
            if filter_text.lower() not in searchable:
                continue
            if status_filter != "All" and item_status != status_filter:
                continue
            filtered.append(item)
        for item in reversed(filtered):
            item_status = (item.get("verification") or {}).get("status", "unknown")
            with st.expander(
                f"{str(item.get('image_id', 'unknown'))[:16]} — {item_status.replace('_', ' ').title()}",
                expanded=False,
            ):
                st.json(item.get("assessment", {}), expanded=False)
        stats = dashboard_statistics(history)
        st.markdown("#### Processed-case dashboard")
        metric_columns = st.columns(4)
        metric_columns[0].metric("Processed cases", stats["total_processed_cases"])
        metric_columns[1].metric("Agreement", stats["direct_agreement_cases"])
        metric_columns[2].metric("Disagreement", stats["direct_disagreement_cases"])
        metric_columns[3].metric("Taxonomy mismatch", stats["taxonomy_mismatch_cases"])
    st.download_button(
        "Download unified assessment (JSON)",
        data=json.dumps(result.get("assessment", {}), indent=2),
        file_name=f"{result['image_id'][:16]}_unified_assessment.json",
        mime="application/json",
        key="phase4_assessment_download",
    )


def _render_saved_verification(active: dict) -> None:
    verification = active.get("verification")
    if not verification:
        return
    status = verification.get("status", "verification_unavailable")
    narrative = verification.get("narrative", "Verification result is unavailable.")
    if status == "agreement":
        st.success(narrative)
    elif status in {"disagreement", "verification_unavailable"}:
        st.error(narrative)
    else:
        st.warning(narrative)
    cbm_column, auditor_column, verification_column = st.columns(3)
    with cbm_column:
        st.markdown("#### CBM")
        prediction = active.get("cbm", {}).get("prediction")
        if prediction:
            st.metric("Predicted diagnosis", prediction["diagnosis"]["predicted_class"])
        else:
            st.caption("No CBM prediction is available.")
    with auditor_column:
        st.markdown("#### Independent Visual Auditor")
        prediction = active.get("auditor", {}).get("prediction")
        if prediction:
            raw_class = prediction["predicted_class"]
            canonical_class = canonical_auditor_class(raw_class)
            st.metric("Predicted diagnosis", canonical_class or raw_class)
            if canonical_class and canonical_class != raw_class:
                st.caption(f"Raw model label: {raw_class}")
        else:
            st.caption("No Auditor prediction is available.")
    with verification_column:
        st.markdown("#### Verification")
        st.metric("Status", status.replace("_", " ").title())
        if verification.get("cbm_canonical_class") or verification.get(
            "auditor_canonical_class"
        ):
            st.caption(
                "Canonical labels: CBM "
                f"{verification.get('cbm_canonical_class') or 'unmapped'} · Auditor "
                f"{verification.get('auditor_canonical_class') or 'unmapped'}"
            )
        comparison = verification.get("probability_comparison")
        if comparison:
            shared_probability_chart(
                comparison["cbm_conditional"],
                comparison["auditor_conditional"],
            )
            st.json(comparison, expanded=False)
        st.json(
            {
                "CBM confidence": verification.get("cbm_confidence"),
                "Auditor confidence": verification.get("auditor_confidence"),
                "Confidence difference": verification.get("confidence_difference"),
            },
            expanded=False,
        )
    assessment = active.get("assessment")
    if assessment:
        st.download_button(
            "Download unified assessment (JSON)",
            data=json.dumps(assessment, indent=2),
            file_name=f"{active['image_id'][:16]}_unified_assessment.json",
            mime="application/json",
            key="active_assessment_download",
        )


def render_phase4_verification() -> None:
    st.subheader("Independent cross-system verification")
    st.warning(
        "Research prototype only. Agreement is not correctness, disagreement is not a "
        "ground-truth finding, and the predictions are not clinically validated."
    )
    active = st.session_state.get(ACTIVE_ASSESSMENT_KEY)
    if not active:
        st.info(
            "No image assessment is available. Please upload an image and complete Image "
            "Analysis before accessing Cross-System Verification."
        )
        st.button(
            "Go to Image Analysis",
            type="primary",
            on_click=_navigate_to_image_analysis,
            key="verification_go_to_image_analysis",
        )
        return

    st.caption(f"Active image ID: {active.get('image_id', 'unknown')}")
    raw_image = active.get("image_bytes")
    if raw_image:
        metadata = active.get("image_metadata", {})
        try:
            preview, _ = inference.decode_image_upload(
                metadata.get("filename", "assessment.png"),
                raw_image,
            )
            st.image(preview, caption="Image reused from Image Analysis", use_container_width=True)
        except ValueError as error:
            st.warning(f"The stored image preview is unavailable: {error}")
    else:
        st.info(
            "This restored saved assessment contains inference results but no retained image "
            "content, so only its stored outputs can be displayed."
        )

    _display_model_results(active)
    cbm_success = active.get("cbm", {}).get("status") == "success"
    auditor_success = active.get("auditor", {}).get("status") == "success"
    if not cbm_success or not auditor_success:
        st.warning(
            "Verification requires successful outputs from both independent models. "
            "No agreement, disagreement, or probability comparison has been fabricated."
        )
        _render_saved_verification(active)
        return

    if active.get("verification") is None:
        if st.button(
            "Verify existing model outputs",
            type="primary",
            key="verification_run_existing_outputs",
        ):
            verification = verify_orchestrated_result(active)
            assessment = build_unified_assessment(active, verification)
            active = store_verification(
                st.session_state,
                active["image_id"],
                verification,
                assessment,
            )
            append_history(st.session_state, active)
            upsert_case_history(
                PROJECT_ROOT / "outputs" / "phase4" / "case_history.json",
                case_history_record(active),
            )
            st.rerun()
        st.info("Verification will use the two inference results already stored for this image.")
    else:
        _render_saved_verification(active)
    explanations = active.get("explanations", {})
    if explanations:
        explanation_columns = st.columns(2)
        for column, system in zip(explanation_columns, ("cbm", "auditor")):
            explanation = explanations.get(system)
            if explanation and explanation.get("overlay_path"):
                image_path = Path(explanation["overlay_path"])
                if image_path.is_file():
                    column.image(
                        str(image_path),
                        caption=f"{system.upper()} Grad-CAM sensitivity",
                        use_container_width=True,
                    )


def render_project_overview() -> None:
    st.markdown(
        """
        <div class="ui-hero">
          <div class="ui-kicker" style="color:#A9C5CB;">Unified research dashboard</div>
          <h2 style="margin:.35rem 0 .45rem;">Unified Dermatological AI Assessment</h2>
          <p>Concept-based reasoning, independent visual analysis, and internal verification in one explainable AI system.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    start, status = st.columns([1, 3.2], gap="large")
    with start:
        if st.button("Start new analysis", type="primary", use_container_width=True, key="overview_start"):
            st.session_state["phase5_navigation"] = "Image Analysis"
            st.rerun()
    with status:
        st.caption("System status  ·  Frozen checkpoints  ·  Local inference")

    st.markdown("#### System architecture")
    architecture_flow()
    architecture_details = st.columns(4)
    with architecture_details[0]:
        with st.expander("Original image"):
            st.write("One validated dermoscopic image is identified by SHA-256 and remains local.")
    with architecture_details[1]:
        with st.expander("CBM"):
            st.write("Derm7pt; ImageNet ResNet-18; seven concept heads; 19D bottleneck; five diagnosis classes.")
    with architecture_details[2]:
        with st.expander("Visual auditor"):
            st.write("HAM10000; EfficientNet-B0; direct seven-class diagnostic prediction.")
    with architecture_details[3]:
        with st.expander("Verification"):
            st.write("Versioned compatibility mapping, probability comparison and uncertainty classification.")

    st.markdown("#### System components")
    cards = st.columns(3)
    with cards[0]:
        system_card(
            "CBM",
            "Concept Bottleneck Model",
            "ResNet-18 · 7 concept heads · 19D bottleneck · 5 diagnostic classes",
        )
    with cards[1]:
        system_card(
            "Auditor",
            "Independent Visual Auditor",
            "EfficientNet-B0 · direct image features · 7 HAM10000 classes",
        )
    with cards[2]:
        system_card(
            "Verification",
            "Cross-System Engine",
            "Direct matches, mismatch mapping, uncertainty and completed-inference status",
        )

    st.markdown("#### Existing validation indicators")
    cbm_validation, auditor_validation = st.columns(2)
    with cbm_validation:
        st.caption("CBM — existing same-cohort Derm7pt validation evidence")
        c1, c2, c3 = st.columns(3)
        c1.metric("Macro-F1", "0.4259")
        c2.metric("Melanoma recall", "55.74%")
        c3.metric("Melanoma specificity", "81.69%")
    with auditor_validation:
        st.caption("Auditor — existing HAM10000 validation evidence")
        a1, a2, a3 = st.columns(3)
        a1.metric("Macro-F1", "0.724657")
        a2.metric("Balanced accuracy", "77.29%")
        a3.metric("Melanoma recall", "69.18%")

    st.warning(
        "These are non-comparable, selection-conditioned validation metrics from different datasets. "
        "Neither result establishes clinical effectiveness."
    )


def main() -> None:
    st.set_page_config(
        page_title="Melanoma CBM | Research Demo",
        page_icon="🔬",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_frontend_theme()
    render_sidebar_brand(PROJECT_ROOT)
    st.title("Melanoma Concept Bottleneck Research Prototype")
    st.error(
        "This application is an academic research prototype for explainable dermatological "
        "image analysis. It has not been clinically validated and must not be used as a "
        "substitute for professional medical diagnosis or treatment."
    )
    run_dirs = available_run_directories()
    if not run_dirs:
        st.warning("No saved validation runs found. The evaluation dashboard is unavailable until run artifacts are restored.")

    navigation = st.sidebar.radio(
        "Workspace",
        ["Overview", "Image Analysis", "Saved Evaluation", "Cross-System Verification", "Analysis History"],
        key="phase5_navigation",
    )
    if navigation == "Overview":
        render_project_overview()
    elif navigation == "Image Analysis":
        page_header(
            "Image Analysis",
            "Upload one dermoscopic image and run the CBM and independent visual auditor.",
        )
        render_demo(run_dirs)
    elif navigation == "Saved Evaluation":
        page_header(
            "Saved Evaluation",
            "Review existing validation evidence without starting a new model run.",
        )
        render_evaluation_dashboard(run_dirs)
    elif navigation == "Cross-System Verification":
        page_header(
            "Cross-System Verification",
            "Compare completed model outputs without creating an additional diagnostic model.",
        )
        render_phase4_verification()
    else:
        page_header(
            "Analysis History",
            "Search processed-case metadata and export available assessment records.",
        )
        history_by_id = {
            item.get("assessment_id", item.get("image_id")): item
            for item in load_case_history(
                PROJECT_ROOT / "outputs" / "phase4" / "case_history.json"
            )
            if item.get("assessment_id", item.get("image_id"))
        }
        history_by_id.update(
            {
                item.get("assessment_id", item.get("image_id")): item
                for item in st.session_state.setdefault("phase4_history", [])
                if item.get("assessment_id", item.get("image_id"))
            }
        )
        history = list(history_by_id.values())
        if not history:
            st.info("No processed cases in this session.")
        else:
            query = st.text_input("Search case ID or verification status")
            filtered = [
                item
                for item in history
                if query.lower()
                in f"{item.get('image_id', '')} {(item.get('verification') or {}).get('status', '')}".lower()
            ]
            for item in reversed(filtered):
                status = (item.get("verification") or {}).get("status", "unknown")
                with st.expander(
                    f"{str(item.get('image_id', 'unknown'))[:16]} — "
                    f"{status.replace('_', ' ').title()}"
                ):
                    st.json(item.get("assessment", {}), expanded=False)
                    if all(key in item for key in ("cbm", "auditor", "execution")):
                        st.button(
                            "Open this saved assessment",
                            key=(
                                "restore_assessment_"
                                f"{item.get('assessment_id', item['image_id'])}"
                            ),
                            on_click=_restore_history_item,
                            args=(item,),
                        )


if __name__ == "__main__":
    main()
