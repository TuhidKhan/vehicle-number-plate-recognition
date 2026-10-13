"""Plate text extraction and enhancement.

Text is read with fast-plate-ocr, OCR models trained only on licence plates
(one-line and two-line plates from many countries). Two models read every
plate and the more confident reading is kept, which fixes most single-model
mistakes. The models read best from the original crop.

A sharpened, enlarged copy of each plate is also produced for viewing and
downloading: upscale -> denoise -> contrast boost -> sharpen.
"""

import cv2
import numpy as np
from fast_plate_ocr import LicensePlateRecognizer

# ---- Settings (change these to tune text extraction) ----------------------
OCR_MODELS = ("cct-s-v2-global-model", "cct-xs-v2-global-model")
MIN_CONFIDENCE = 0.7   # readings below this are reported as not readable
ENHANCED_HEIGHT = 160  # plate height in pixels in the enhanced image
# ---------------------------------------------------------------------------


def load_readers() -> list[LicensePlateRecognizer]:
    """Load the plate OCR models (downloaded automatically on first use)."""
    return [LicensePlateRecognizer(name, device="cpu") for name in OCR_MODELS]


def enhance_plate(plate: np.ndarray) -> np.ndarray:
    """Return a larger, sharper and clearer copy of the plate."""
    # 1. Upscale so every character has enough pixels.
    scale = max(ENHANCED_HEIGHT / plate.shape[0], 1.0)
    image = cv2.resize(plate, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # 2. Remove noise and compression artefacts.
    image = cv2.fastNlMeansDenoisingColored(image, None, 5, 5, 7, 21)

    # 3. Boost contrast between the characters and the plate (on brightness only).
    lightness, a, b = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2LAB))
    lightness = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(lightness)
    image = cv2.cvtColor(cv2.merge((lightness, a, b)), cv2.COLOR_LAB2BGR)

    # 4. Sharpen character edges (unsharp mask).
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=2)
    return cv2.addWeighted(image, 1.5, blurred, -0.5, 0)


def _read(reader: LicensePlateRecognizer, plate_rgb: np.ndarray) -> tuple[str, float]:
    """Read one plate with one model. Returns (text, average character confidence)."""
    prediction = reader.run(plate_rgb, return_confidence=True)[0]
    text = prediction.plate.replace("_", "")
    confidence = float(np.mean(prediction.char_probs[:len(prediction.plate)])) if text else 0.0
    return text, confidence


def read_plate_text(readers: list[LicensePlateRecognizer], plate: np.ndarray) -> dict:
    """Read the plate number and create its enhanced image.

    Returns {"text", "ocr_confidence", "enhanced"}. "text" is empty when no
    reading is confident enough (for example, a tiny distant plate).
    """
    plate_rgb = cv2.cvtColor(plate, cv2.COLOR_BGR2RGB)
    text, confidence = max((_read(reader, plate_rgb) for reader in readers), key=lambda r: r[1])
    if confidence < MIN_CONFIDENCE:
        text = ""

    return {"text": text, "ocr_confidence": confidence, "enhanced": enhance_plate(plate)}
