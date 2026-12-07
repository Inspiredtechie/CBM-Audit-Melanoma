# Independent Visual Auditor Model Card

## Intended use

Research-only visual classification of HAM10000 dermoscopic images into seven diagnostic categories.

## Not for

- Clinical diagnosis
- Clinical triage
- Replacement of a dermatologist
- Population-level calibration claims

## Inputs

One RGB dermoscopic image. The inference API resizes to 224 x 224 and applies ImageNet normalization.

## Outputs

Seven softmax probabilities, predicted class, model identity, checkpoint hash, preprocessing configuration, inference device, and optional Grad-CAM paths.

## Model

- Architecture: EfficientNet-B0
- Pretraining: torchvision EfficientNet-B0 ImageNet weights
- Training: HAM10000 training partition
- Selection: validation macro-F1
- Independence: no CBM input or intermediate representation

## Dataset

HAM10000 manifest with 7,119 training, 1,458 validation, and 1,438 test rows. Phase 2.2.1 unresolved similarity and provenance limitations remain.

## Important limitations

Validation-only metrics do not establish test performance. Softmax values are not claimed to be clinically calibrated probabilities. Grad-CAM shows model sensitivity, not lesion boundaries or causality.
