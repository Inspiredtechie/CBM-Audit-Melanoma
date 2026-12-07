# Final Setup and Execution Guide

## Environment

The implemented environment was Python 3.13.5 with PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, Streamlit 1.45.1, scikit-learn 1.6.1, pandas 2.2.3 and Pillow 11.1.0.

## Install

```powershell
python -m pip install -r requirements.txt
python -m pip install -r cbm_inference/requirements.txt
```

## Run

```powershell
streamlit run app/streamlit_app.py
```

## Tests

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

## Frozen checkpoint verification

Use the configured package inference API and SHA-256 checks. Do not copy, retrain or replace frozen checkpoint files.
