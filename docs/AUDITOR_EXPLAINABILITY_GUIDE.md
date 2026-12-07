# Auditor Explainability Guide

The auditor implements independent Grad-CAM for EfficientNet-B0. The target layer is the final feature block, `model.features[-1]`.

`IndependentAuditorInference.explain()` supports predicted-class or user-selected target-class heatmaps and writes:

- `original.png`
- `heatmap.png`
- `overlay.png`

Example:

```python
explanation = api.explain("image.jpg", "output_dir", target_class=0)
```

Grad-CAM is a model-sensitivity visualization. It does not identify lesion boundaries, establish clinical causal features, or prove that the prediction is correct. Invalid target classes outside IDs 0-6 raise `ValueError`.
