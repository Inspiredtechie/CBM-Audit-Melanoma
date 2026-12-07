# Final System Architecture

```text
Original dermoscopic image
  -> input validation and SHA-256 image identifier
  -> independent CBM preprocessing and frozen inference
  -> independent auditor preprocessing and frozen inference
  -> completed CBM/auditor output collection
  -> compatibility mapping
  -> restricted probability and uncertainty comparison
  -> unified assessment
  -> explainability, history and export
```

## Components

- CBM: standalone frozen Derm7pt inference package
- Auditor: standalone frozen HAM10000 EfficientNet-B0 inference package
- Orchestrator: independent invocation and failure recording
- Compatibility: versioned direct and unmatched taxonomy mapping
- Verification: agreement, disagreement, mismatch, uncertainty and unavailable decisions
- Assessment: unified structured presentation object
- Streamlit: research interface and report export

The verification engine is not a diagnostic classifier and does not combine probabilities into a trained consensus.
