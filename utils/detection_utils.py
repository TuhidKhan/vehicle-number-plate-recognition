"""Number plate detection with a pretrained YOLO model.

The model (YOLO11s fine-tuned on licence plates) is downloaded once from
Hugging Face and saved in the project folder. No training is performed.
"""

import shutil
from pathlib import Path

import cv2
import numpy as np
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

# ---- Settings (change these to tune detection) ----------------------------
HF_REPO_ID = "morsetechlab/yolov11-license-plate-detection"
HF_FILENAME = "license-plate-finetune-v1s.pt"
MODEL_PATH = Path(__file__).resolve().parent.parent / "plate_detector_yolo11s.pt"

IMAGE_SIZE = 1280         # higher than the default 640 so small, distant plates are found
DEFAULT_CONFIDENCE = 0.25
CROP_PADDING = 0.04       # small border around each plate; the OCR models read tight crops best

BOX_COLOR = (0, 200, 0)          # BGR, plates that were read
UNREADABLE_COLOR = (0, 140, 255)  # BGR, plates that could not be read
LABEL_TEXT_COLOR = (255, 255, 255)
# ---------------------------------------------------------------------------


def load_model() -> YOLO:
    """Load the plate detector, downloading the weights on first use."""
    if not MODEL_PATH.exists():
        downloaded = hf_hub_download(repo_id=HF_REPO_ID, filename=HF_FILENAME)
        shutil.copy(downloaded, MODEL_PATH)
    return YOLO(str(MODEL_PATH))


def detect_plates(model: YOLO, image: np.ndarray, confidence: float = DEFAULT_CONFIDENCE) -> list[dict]:
    """Find number plates in a BGR image.

    Returns one dict per plate, {"box": (x1, y1, x2, y2), "confidence": float},
    ordered left to right as they appear in the image.
    """
    result = model.predict(image, conf=confidence, imgsz=IMAGE_SIZE, verbose=False)[0]

    plates = [
        {"box": tuple(int(v) for v in box), "confidence": float(score)}
        for box, score in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist())
    ]
    return sorted(plates, key=lambda plate: plate["box"][0])


def crop_plate(image: np.ndarray, box: tuple, padding: float = CROP_PADDING) -> np.ndarray:
    """Cut the plate out of the image with a small border, staying inside the image."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box
    pad_x, pad_y = int((x2 - x1) * padding), int((y2 - y1) * padding)
    x1, y1 = max(x1 - pad_x, 0), max(y1 - pad_y, 0)
    x2, y2 = min(x2 + pad_x, width), min(y2 + pad_y, height)
    return image[y1:y2, x1:x2].copy()


def draw_plates(image: np.ndarray, plates: list[dict]) -> np.ndarray:
    """Draw a numbered box around every plate. Plates without text are drawn in orange."""
    annotated = image.copy()
    thickness = max(2, image.shape[1] // 500)
    font_scale = max(0.6, image.shape[1] / 1600)

    for index, plate in enumerate(plates, start=1):
        x1, y1, x2, y2 = plate["box"]
        color = BOX_COLOR if plate.get("text") else UNREADABLE_COLOR
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

        label = str(index)
        (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        top = max(y1 - text_h - baseline - 6, 0)
        cv2.rectangle(annotated, (x1, top), (x1 + text_w + 10, top + text_h + baseline + 6), color, -1)
        cv2.putText(annotated, label, (x1 + 5, top + text_h + 3),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, LABEL_TEXT_COLOR, thickness, cv2.LINE_AA)

    return annotated
