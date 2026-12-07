# Independent HAM10000 Visual Auditor

This package implements the separate seven-class visual auditor. It imports no CBM module and does not consume CBM weights, embeddings, predictions, or Grad-CAM outputs.

## Commands

```powershell
python -m unittest discover -s tests -p "test_phase3_ham10000_auditor.py" -v
python -m scripts.train_ham10000_auditor --architecture efficientnet_b0 --epochs 20 --batch-size 16 --freeze-epochs 2 --seed 43
python -m scripts.evaluate_ham10000_auditor_validation --checkpoint <best_checkpoint.pth> --output-dir <output_dir>
```

Test evaluation is locked. It requires separate explicit authorization and is not executed during Phase 3.
