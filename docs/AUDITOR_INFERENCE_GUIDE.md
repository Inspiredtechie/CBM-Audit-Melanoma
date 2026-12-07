# Auditor Inference Guide

Use `independent_auditor.inference.IndependentAuditorInference`.

Supported inputs:

- image file path
- bytes
- file-like object

The API converts input to RGB, resizes to 224 x 224, normalizes with ImageNet mean and standard deviation, loads the checkpoint, and returns:

- `predicted_class`
- `predicted_class_name`
- `class_probabilities`
- `model_name`
- `model_version`
- `checkpoint_hash`
- `preprocessing_config`
- `inference_device`
- `explanation_available`

Example:

```python
from independent_auditor.inference import IndependentAuditorInference

api = IndependentAuditorInference("best_checkpoint.pth", device="cpu")
result = api.predict("image.jpg")
```
