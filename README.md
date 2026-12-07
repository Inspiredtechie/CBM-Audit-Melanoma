# Concept Bottleneck Model for Explainable Melanoma Detection

This repository is a research prototype for five-class diagnosis prediction with seven Derm7pt clinical concepts. It is **not a medical device**, does not provide a diagnosis, and must not be used for clinical decisions.

## Current implementation status

The repository contains a frozen ResNet-18 image-only baseline, a historical concept predictor and CBM path, plus a new, versioned validation-only research experiment:

```text
image
  ├── ResNet-18 image-only baseline (comparison)
  ├── frozen ResNet-18 concept predictor
  │      └── seven ordered softmax concept blocks (19 values)
  │             └── versioned five-class diagnosis head
  └── independently trained EfficientNet-B0 image classifier (auditor)
         └── probability disagreement, confidence, and perturbation review
```

The current legacy image demo still loads the historical CBM checkpoints. The versioned candidate paths are separate: [`scripts/run_research_system_v1.py`](scripts/run_research_system_v1.py) creates the original v1 experiment, while [`scripts/run_oof_ensemble_cbm_v2.py`](scripts/run_oof_ensemble_cbm_v2.py) creates a case-grouped cross-fitted fold-ensemble candidate. [`scripts/infer_research_system_v1.py`](scripts/infer_research_system_v1.py) runs a local image through either saved run without changing the legacy demo.

The original v1 candidate used 413 training and 203 validation cases. Its diagnosis head uses **in-sample** predictions from the frozen concept predictor for training features, not OOF features. A separately saved Phase 14 v2 candidate uses one case-grouped OOF concept feature per training case and deploys the same five fold concept models as an ensemble. It removes the legacy OOF/full-training-checkpoint substitution, but training uses one held-out branch per case while deployment averages five branches; fold variation and this aggregation difference remain limitations. Neither candidate accessed the 395-case historical test partition. Validation results are exploratory and selection-conditioned: the concept checkpoint, baseline, auditor, and diagnosis head were selected or assessed using the same validation cohort at different stages.

The latest recorded cross-fitted validation accuracy/macro-F1 were 0.5714/0.4055, compared with 0.5714/0.4259 for v1 and 0.6700/0.5655 for the frozen ResNet-18 baseline. **The cross-fitted candidate did not improve macro-F1; no superiority claim is supported.** These are historical, selection-conditioned research results, not clinical evidence. The run artifacts are not distributed in this repository. See [`docs/FINAL_MODEL_PERFORMANCE_REPORT.md`](docs/FINAL_MODEL_PERFORMANCE_REPORT.md) and [`docs/FINAL_RESEARCH_LIMITATIONS.md`](docs/FINAL_RESEARCH_LIMITATIONS.md).

## Environment

The validated environment was Python 3.13.5, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, NumPy 2.1.3, pandas 2.2.3, scikit-learn 1.6.1, Pillow 11.1.0, and matplotlib 3.10.0. CUDA was available on an NVIDIA GeForce RTX 4060 Laptop GPU. See [`requirements.txt`](requirements.txt); choose the PyTorch wheel for your platform and accelerator from the official PyTorch installation selector.

On Windows PowerShell, from the repository root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# Install the matching PyTorch/torchvision wheel first, e.g. the validated CUDA 12.8 build.
python -m pip install -r requirements.txt
```

The Derm7pt dataset is expected outside this repository at `..\Datasets\Derm7pt`; the source `meta\train_indexes.csv` and `meta\valid_indexes.csv` must be available. The runner accepts `--dataset-root` to use another local copy. Derived metadata and run outputs are generated locally under `outputs/` and are not tracked. Dataset license terms prohibit redistribution; keep images and private data local.

## Run the versioned validation experiment

This command trains a new diagnosis head, performs train/validation-only evaluation, and writes to a unique run directory. It does not read the test split. Re-running trains again and conditions another selection on the same validation cases; use a new protocol and independent data for confirmatory evaluation.

```powershell
python .\scripts\run_research_system_v1.py --dataset-root ..\Datasets\Derm7pt --device cuda --bootstrap-replicates 500
```

Use `--device cpu` where CUDA is unavailable. `--no-gradcam` skips visualizations. Do not supply an existing `--output-dir`; the runner refuses to overwrite it.

### Reproduce the cross-fitted Phase 14 candidate

This command trains five concept folds grouped by `case_num`, fits the diagnosis head on held-out-fold concept features, selects the head epoch on the existing validation cohort, and writes a new timestamped directory. Expect several minutes on the validated RTX 4060 Laptop GPU; it does not access the test split.

```powershell
python .\scripts\run_oof_ensemble_cbm_v2.py --dataset-root ..\Datasets\Derm7pt --device cuda --bootstrap-replicates 500
```

The Phase 14 candidate saved in this repository was produced by that command. The independent artifact verifier can check fold assignment, hashes, feature ordering, the same 203 validation case IDs and labels, and recomputed per-case metrics without retraining:

```powershell
python .\scripts\verify_oof_ensemble_run.py --dataset-root ..\Datasets\Derm7pt
python .\scripts\verify_phase14_validation.py --dataset-root ..\Datasets\Derm7pt
```

## Run local single-image inference

Point inference to the exact versioned run created above. Use a dataset image only for a local smoke test; the script does not upload or copy the input image. It creates a new output directory and refuses to overwrite one.

```powershell
python .\scripts\infer_research_system_v1.py `
  --image ..\Datasets\Derm7pt\images\NFL\Nfl068.jpg `
  --run-dir .\outputs\research_system_v1\run_20261024T200115_309824Z `
  --modality dermoscopic `
  --device cpu
```

`--modality dermoscopic` is required; the current checkpoints do not support clinical photographs. Add `--case-id <documented-id>` only when the identifier is known from a trusted source; it is never inferred from the filename. Replace the image and run paths as needed. `--no-gradcam` suppresses the local overlay. The output identifies the primary CBM result, seven concepts, checkpoint identifiers and hashes, the baseline and independent auditor, class-probability differences, concept-block intervention sensitivity, and review flags. The diagnosis head is nonlinear, so the system reports block-replacement sensitivity rather than additive concept contributions. Confidence/stability cutoffs are research heuristics, not clinical thresholds; the auditor is not ground truth or a validated error detector.

## Launch the local presentation interface

After completing the environment setup above and ensuring authorized model checkpoints and any required versioned run artifacts are present locally, launch the UI from the repository root:

```powershell
python -m streamlit run .\app\streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Open the local address printed by Streamlit (normally `http://127.0.0.1:8501`). The server is bound to loopback and the application performs model inference locally; uploaded images are not sent to an external service or retained as files. The interface loads checkpoints once per selected run/device in Streamlit's resource cache. Select **Image demonstration**, upload a JPEG/PNG/WebP lesion image, confirm that it is dermoscopic, review the displayed resize/normalization status, then choose **Run local research inference**. Clinical photographs are unsupported and cannot be run through this pipeline. The results lead with one primary five-class CBM prediction and its seven concept distributions/intervention sensitivity, followed by independent auditor verification and a secondary baseline comparison. Disagreement is a review flag, not a determination of which model is correct. A demonstration upload has **no ground truth** attached and the UI does not infer one.

This source-only repository does not distribute model checkpoints, datasets, or saved runs. Obtain any required artifacts through an authorized source and place them at the paths expected by the code before running inference. The app uses an explicit light theme with dark, high-contrast text and controls so operating-system/browser dark-mode preferences do not make text disappear. After a theme change, stop the old Streamlit process with Ctrl+C and run the launch command again; then refresh the page.

The **Saved evaluation** tab reads existing `validation_report.json`, `experiment_config.json`, and per-case validation audit records; it does not retrain models or rewrite run artifacts. It displays same-cohort diagnosis and concept metrics, confusion matrices, bootstrap intervals, auditor agreement, and the observed relationship between disagreement/review flags and actual CBM errors against validation labels. These are selection-conditioned validation results. Training counts are identified separately; historical test results are not loaded because prior test exposure is unknown.

### Demonstration recovery

- **Streamlit or Python dependency missing:** activate the project virtual environment and install `requirements.txt`. Install the PyTorch/torchvision wheel appropriate to the machine before the pinned requirements if the platform requires a CUDA-specific index.
- **No run listed:** restore `outputs\research_system_v1\<run>\experiment_config.json`, `validation_report.json`, `aligned_diagnosis_head.pth`, and `train_validation_features.npz`, or run the validation experiment once as described above. Do not retrain as part of a live demo.
- **Checkpoint error:** preserve the message shown in the UI; verify that the baseline, concept, EfficientNet-B0 auditor, and versioned CBM checkpoints exist and match the run config hashes.
- **Image rejected:** use a decodable JPEG, PNG, or WebP image, minimum 64 × 64, no more than 12,000 pixels on either side, 40 megapixels total, and 20 MB encoded size.
- **CUDA unavailable or out of memory:** choose CPU in the interface. This is slower but uses the same frozen weights and preprocessing.
- **Browser cannot connect:** keep Streamlit running in its terminal and open the printed loopback URL. Stop it with Ctrl+C when the demonstration ends.
- **No Grad-CAM:** check that Matplotlib is installed and rerun inference; inference failures are shown in the UI rather than silently replaced with a diagnosis-only result.

## Tests

Run the focused research-system tests:

```powershell
python -m unittest discover -s tests -p "test_research_system_v1.py" -v
```

Run all tests (some tests require locally available datasets, checkpoints, and generated run artifacts):

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

Syntax-check the local app, training and verification tools:

```powershell
python -m py_compile .\app\streamlit_app.py .\scripts\run_research_system_v1.py .\scripts\run_oof_ensemble_cbm_v2.py .\scripts\infer_research_system_v1.py .\scripts\finalize_oof_ensemble_run.py .\scripts\verify_oof_ensemble_run.py .\scripts\verify_phase14_validation.py
```

The full presentation demo acceptance tests can be run directly:

```powershell
python -m unittest discover -s tests -p "test_research_demo.py" -v
```

## Historical baseline and data-governance boundary

The historical baseline was a ResNet-18 five-class classifier. Its saved results reported test accuracy 66.08%, test macro-F1 47.19%, and melanoma-group recall 48.51%; the best validation macro-F1 was 56.55% at epoch 6. These are historical saved metrics, not a fresh evaluation. The baseline training script hard-codes and reads all three splits, including the historical test split, and writes to `outputs\baseline`; **do not rerun it** without explicit approval, an isolated copy, and an approved test protocol. Prior test exposure remains unknown, so those saved test metrics are not evidence of an untouched holdout.

Skin-tone subgroup labels are absent. Fairness performance is therefore not measurable from the current data. Expert reviewer distribution remains blocked pending institutional and dataset-custodian approval. See [`docs/FAIRNESS_READINESS_REPORT.md`](docs/FAIRNESS_READINESS_REPORT.md) and [`docs/AUDITOR_DATA_AND_SPLIT_LIMITATIONS.md`](docs/AUDITOR_DATA_AND_SPLIT_LIMITATIONS.md).

## Key documents and artifacts

- [`docs/SYSTEM_ARCHITECTURE_FINAL.md`](docs/SYSTEM_ARCHITECTURE_FINAL.md) — system components and data flow.
- [`docs/AUDITOR_MODEL_CARD.md`](docs/AUDITOR_MODEL_CARD.md) — intended use, evaluation scope, and limitations.
- [`docs/AUDITOR_INFERENCE_GUIDE.md`](docs/AUDITOR_INFERENCE_GUIDE.md) — local inference details.
- [`docs/AUDITOR_EXPLAINABILITY_GUIDE.md`](docs/AUDITOR_EXPLAINABILITY_GUIDE.md) — interpretation limits for model explanations.
- [`docs/FINAL_MODEL_PERFORMANCE_REPORT.md`](docs/FINAL_MODEL_PERFORMANCE_REPORT.md) — summary of historical research results.
- [`docs/FINAL_RESEARCH_LIMITATIONS.md`](docs/FINAL_RESEARCH_LIMITATIONS.md) — data, evaluation, and clinical-use caveats.
- [`docs/FAIRNESS_READINESS_REPORT.md`](docs/FAIRNESS_READINESS_REPORT.md) — what fairness can and cannot currently be assessed.
- [`app/streamlit_app.py`](app/streamlit_app.py) — local presentation interface.

Datasets, patient/reviewer images, restricted reviewer mappings, model checkpoints, generated outputs, and local editor settings are intentionally excluded from the public source repository.