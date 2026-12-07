# Frozen Derm7pt CBM inference package

This package provides inference code for the selected, frozen Derm7pt concept bottleneck model (CBM) for integration into another application. Model checkpoint files are intentionally not distributed in this source-only repository; authorized checkpoint files must be obtained separately and placed in `checkpoints/`. The package does not import the training runner, load the independent visual auditor, access datasets, or train models.

## Architecture

```text
Dermoscopic image
  -> RGB, resize to 224 x 224, ImageNet normalization
  -> frozen ResNet-18 with seven concept heads
  -> ordered softmax blocks [3, 3, 3, 2, 3, 2, 3] (19 probabilities)
  -> diagnosis MLP: 19 -> 128 -> 5
  -> BCC, Nevus, Melanoma, Miscellaneous, SK
```

The diagnosis head consumes concept probabilities, not hard concept labels. Concept order, category labels, and diagnosis order are frozen in `inference_config.json`.

## Usage

From the repository root:

```python
from pathlib import Path

from cbm_inference import CBMInference

model = CBMInference(device="auto")  # explicitly use "cpu" or "cuda" if desired
result = model.predict(
    Path("lesion.jpg"),
    modality="dermoscopic",
)

payload = result.to_dict()  # JSON-serializable dict for an application/API response
print(payload["concepts"]["pigment_network"]["probabilities"])
print(payload["concepts"]["pigment_network"]["predicted_class"])
print(payload["diagnosis"]["probabilities"])
print(payload["diagnosis"]["predicted_class"])
```

`predict` also accepts encoded `bytes` (with optional `filename="image.png"`) and a decoded `PIL.Image.Image`. Construct one `CBMInference` instance at application startup and reuse it for requests. An explicit CUDA request raises an actionable error if CUDA is unavailable; `"auto"` selects CPU in that case.

The API rejects unsupported formats, unreadable/empty files, images smaller than 64 pixels on either side, dimensions above 12,000 pixels, images over 40 megapixels, and encoded files larger than 20 MiB. Only dermoscopic modality is accepted. Errors are raised as `ValueError`, `FileNotFoundError`, `TypeError`, or `RuntimeError`; callers should surface them rather than converting them to successful predictions.

## Input/output schema

`InferenceResult.to_dict()` returns:

- `model`: model version, architecture, relative checkpoint names, SHA-256 values, and selected device.
- `input`: safe filename, detected format, original size, RGB mode, requested modality, and resized dimensions.
- `preprocessing`: resize and normalization values.
- `concepts`: one entry per concept, each with a `predicted_class`, its `confidence`, and the complete named `probabilities` distribution.
- `diagnosis`: `predicted_class`, `confidence`, and all five named class probabilities.
- `concept_probability_vector`: the ordered 19 values actually fed to the diagnosis MLP.
- `confidence_interpretation`: confidence is the maximum softmax probability and is not calibrated.

Predicted classes and full distributions are separate fields. The model's confidence is not a clinical probability, risk score, or decision threshold.

## Frozen checkpoints and configuration

The package copies are byte-identical to the selected alignment run; initialization verifies hashes and checkpoint metadata before loading:

| Component | Selected epoch | SHA-256 |
|---|---:|---|
| ResNet-18 concept predictor (seven heads) | 14 | `0ce4b6f1115b54edf445afb58ce96d3fbf55266984a42da6aa341ec6975e9a11` |
| MLP diagnosis head | 6 | `5cc2b7da81c32de850cce95e9442e9700bd7d1b00a193a0437f206d1a2d6a310` |

The diagnosis checkpoint records the concept checkpoint hash it was trained against. `CBMInference` checks both package-file hashes and this relationship. Do not edit the checkpoint files or expected hashes to bypass a mismatch. Package checkpoint paths are relative to `inference_config.json`, not to a developer-specific absolute path.

The full training settings, concept and diagnosis mappings, preprocessing, selected epochs, package versions, and model version are in `inference_config.json`. Training run artifacts and histories are not distributed.

## Dependencies and reproduction

The tested versions are recorded in `inference_config.json`; install the package runtime dependencies with:

```powershell
python -m pip install -r .\cbm_inference\requirements.txt
python -m unittest discover -s tests -p test_cbm_inference_package.py -v
```

Install the PyTorch/torchvision wheel variant (CPU or CUDA) appropriate for the deployment host using the official PyTorch installation selector. The smoke tests run on CPU and conditionally exercise CUDA when available.

For a validation-only comparison of archived versus current validation features, without loading test data:

```powershell
python .\scripts\evaluate_frozen_cbm.py `
  --device cpu `
  --validation-reproducibility-only `
  --output-dir .\outputs\final_cbm_evaluation\run_20261118T125157_446480Z
```

The report summary is in `docs/FINAL_MODEL_PERFORMANCE_REPORT.md`. Test results are potentially non-independent because prior test exposure cannot be ruled out. Patient-level split independence was not verified.

## Evaluation summary

The final evaluation generated on the historical 395-case test partition reported accuracy `0.6506`, macro-F1 `0.4228`, weighted-F1 `0.6472`, and macro one-vs-rest ROC-AUC `0.7937`. Melanoma sensitivity was `0.6436` (65/101), specificity `0.8265`, and there were 36 melanoma false negatives. The seven-concept mean accuracy was `0.6857` and mean macro-F1 `0.5883`.

These are research evaluation results, not a clean independent holdout estimate or clinical validation. BCC and SK recall were particularly low, and reported calibration was poor. The historical test partition must not be used for further tuning.

## Known limitations

- The model is research-only and is not a medical device or diagnostic substitute.
- Concept annotations and predictions may be noisy; the bottleneck does not prove that the model reasons like a dermatologist.
- Confidence values are uncalibrated softmax scores. No operating threshold is provided.
- Grad-CAM is a sensitivity visualization, not a segmentation mask or causal explanation.
- Intervention outputs are not clinical counterfactuals.
- Historical test exposure is uncertain, and patient-level independence was not established.
- Training and packaging runtimes differ. Archived-vs-current validation features had MAE `0.000871`, RMSE `0.003436`, maximum difference `0.057594` at streaks for metadata row 932, with one diagnosis prediction flip among 203 validation cases. The original runtime configuration and per-image training input hashes are insufficient to isolate the exact cause. Package inference is deterministic in the tested environment; do not claim bitwise cross-runtime equivalence.
