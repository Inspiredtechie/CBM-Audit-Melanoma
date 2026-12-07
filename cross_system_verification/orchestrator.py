from __future__ import annotations

import hashlib
import io
import uuid
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from PIL import Image, UnidentifiedImageError


SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_original_image(
    image: str | Path | bytes | Image.Image,
    filename: str | None = None,
) -> tuple[bytes, dict]:
    if isinstance(image, Image.Image):
        rgb = image.convert("RGB")
        buffer = io.BytesIO()
        rgb.save(buffer, format="PNG")
        raw = buffer.getvalue()
        filename = filename or "in-memory-image.png"
        format_name = "PNG"
        size = list(rgb.size)
    elif isinstance(image, (str, Path)):
        path = Path(image)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise ValueError("Unsupported image format. Use JPEG, PNG, or WebP.")
        raw = path.read_bytes()
        filename = path.name
        try:
            with Image.open(io.BytesIO(raw)) as source:
                if source.format not in {"JPEG", "PNG", "WEBP"}:
                    raise ValueError("Unsupported image format. Use JPEG, PNG, or WebP.")
                source.verify()
            with Image.open(io.BytesIO(raw)) as source:
                format_name = source.format
                size = list(source.size)
        except (UnidentifiedImageError, OSError) as error:
            raise ValueError("Image could not be decoded.") from error
    elif isinstance(image, bytes):
        raw = image
        filename = filename or "in-memory-image"
        try:
            with Image.open(io.BytesIO(raw)) as source:
                if source.format not in {"JPEG", "PNG", "WEBP"}:
                    raise ValueError("Unsupported image format. Use JPEG, PNG, or WebP.")
                format_name = source.format
                size = list(source.size)
                source.verify()
        except (UnidentifiedImageError, OSError) as error:
            raise ValueError("Image could not be decoded.") from error
    else:
        raise TypeError("Image must be a filesystem path, bytes, or decoded PIL image.")
    if len(raw) > 20 * 1024 * 1024:
        raise ValueError("Image exceeds the 20 MB encoded-size limit.")
    width, height = size
    if width < 64 or height < 64:
        raise ValueError("Image width and height must each be at least 64 pixels.")
    if width > 12000 or height > 12000 or width * height > 40_000_000:
        raise ValueError("Image exceeds the CBM 12,000-pixel or 40-megapixel safety limit.")
    return raw, {
        "filename": filename,
        "format": format_name,
        "original_size": [int(width), int(height)],
        "color_mode": "RGB",
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


class IndependentInferenceOrchestrator:
    def __init__(
        self,
        cbm_model,
        auditor_model,
        *,
        cbm_identity: dict | None = None,
        auditor_identity: dict | None = None,
    ) -> None:
        self.cbm_model = cbm_model
        self.auditor_model = auditor_model
        self.cbm_identity = cbm_identity or {}
        self.auditor_identity = auditor_identity or {}

    def run(
        self,
        image: str | Path | bytes | Image.Image,
        *,
        image_id: str | None = None,
        filename: str | None = None,
    ) -> dict:
        started = utc_now()
        try:
            raw, input_metadata = validate_original_image(image, filename=filename)
        except (FileNotFoundError, OSError, TypeError, ValueError) as error:
            return {
                "image_id": image_id or str(uuid.uuid4()),
                "image": {},
                "execution": {
                    "status": "invalid_image",
                    "started_at": started,
                    "completed_at": utc_now(),
                    "error": str(error),
                },
                "cbm": {"status": "not_started", "prediction": None},
                "auditor": {"status": "not_started", "prediction": None},
            }

        image_id = image_id or hashlib.sha256(raw).hexdigest()
        cbm_output = self._call_independently(
            "cbm",
            lambda: self.cbm_model.predict(
                raw,
                filename=input_metadata["filename"],
                modality="dermoscopic",
            ),
            input_metadata,
        )
        auditor_output = self._call_independently(
            "auditor",
            lambda: self.auditor_model.predict(raw),
            input_metadata,
        )
        succeeded = sum(
            output["status"] == "success"
            for output in (cbm_output, auditor_output)
        )
        if succeeded == 2:
            overall_status = "both_success"
        elif succeeded == 1:
            overall_status = "partial_success"
        else:
            overall_status = "both_failed"
        return {
            "image_id": image_id,
            "image": input_metadata,
            "execution": {
                "status": overall_status,
                "started_at": started,
                "completed_at": utc_now(),
            },
            "cbm": cbm_output,
            "auditor": auditor_output,
        }

    def _call_independently(
        self,
        system: str,
        callable: Callable,
        input_metadata: dict,
    ) -> dict:
        started_performance = time.perf_counter()
        try:
            output = callable()
            if hasattr(output, "to_dict"):
                prediction = output.to_dict()
            elif isinstance(output, dict):
                prediction = output
            else:
                raise TypeError(f"{system} returned an unsupported output type.")
            if system == "cbm":
                return {
                    "status": "success",
                    "duration_seconds": round(time.perf_counter() - started_performance, 6),
                    "prediction": prediction,
                    "model_identity": prediction.get("model", self.cbm_identity),
                }
            return {
                "status": "success",
                "duration_seconds": round(time.perf_counter() - started_performance, 6),
                "prediction": prediction,
                "model_identity": {
                    "model_name": prediction.get("model_name"),
                    "model_version": prediction.get("model_version"),
                    "checkpoint_hash": prediction.get("checkpoint_hash"),
                    **self.auditor_identity,
                },
            }
        except (FileNotFoundError, OSError, RuntimeError, TypeError, ValueError) as error:
            return {
                "status": "failed",
                "duration_seconds": round(time.perf_counter() - started_performance, 6),
                "prediction": None,
                "error": str(error),
                "error_type": type(error).__name__,
            }
