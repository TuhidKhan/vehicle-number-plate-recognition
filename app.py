"""Number Plate Detection - Streamlit application.

Workflow:
    1. Image input      - upload an image or choose a sample
    2. Plate detection  - YOLO11 finds and boxes every number plate
    3. Crop and read    - each plate is cut out and read by two plate OCR models
    4. Results          - plate numbers, with the enhanced plates ready to download
"""

import re
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from utils.detection_utils import DEFAULT_CONFIDENCE, crop_plate, detect_plates, draw_plates, load_model
from utils.ocr_utils import load_readers, read_plate_text

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLES_DIR = PROJECT_ROOT / "dataset" / "input_images"
IMAGE_TYPES = ["jpg", "jpeg", "png", "bmp", "webp"]

st.set_page_config(page_title="Number Plate Detection", layout="wide")

st.markdown(
    """
    <style>
    .block-container { padding-top: 2.5rem; max-width: 1150px; }
    .subtitle { color: #6b7280; margin: 0.25rem 0 1.5rem 0; }
    .label {
        font-size: 0.75rem; font-weight: 600; text-transform: uppercase;
        letter-spacing: 0.06em; color: #6b7280; margin-bottom: 0.35rem;
    }
    .plate-number {
        font-family: "Consolas", "Courier New", monospace; font-size: 1.9rem; font-weight: 700;
        letter-spacing: 0.12em; color: #111827; background: #f3f4f6;
        border: 1px solid #d1d5db; border-radius: 8px; padding: 0.55rem 0.9rem; text-align: center;
    }
    .details { color: #4b5563; font-size: 0.9rem; margin-top: 0.6rem; line-height: 1.6; }
    
        [data-testid="stMetric"], [data-testid="stForm"], [data-testid="stVerticalBlockBorderWrapper"] {
            border-radius:16px;box-shadow:0 3px 12px #14254408;
        }
        .stButton button, .stDownloadButton button {border-radius:10px;font-weight:600}
        [data-testid="stMainBlockContainer"] {max-width:1200px}
        h1,h2,h3 {letter-spacing:-.025em}
        :is(button,a):focus-visible {outline:3px solid #345BEB;outline-offset:3px}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---- Models (loaded once and reused) --------------------------------------
@st.cache_resource(show_spinner="Loading detection model...")
def get_model():
    return load_model()


@st.cache_resource(show_spinner="Loading OCR models...")
def get_readers():
    return load_readers()


# ---- Pipeline ---------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=20)
def process_image(image_bytes: bytes, confidence: float) -> dict:
    """Detect, crop, enhance and read every plate in the image."""
    start = time.perf_counter()
    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)

    plates = detect_plates(get_model(), image, confidence)
    for plate in plates:
        plate["crop"] = crop_plate(image, plate["box"])
        plate.update(read_plate_text(get_readers(), plate["crop"]))

    return {
        "image": image,
        "annotated": draw_plates(image, plates),
        "plates": plates,
        "seconds": time.perf_counter() - start,
    }


# ---- Interface sections -----------------------------------------------------
def label(text: str) -> None:
    st.markdown(f'<div class="label">{text}</div>', unsafe_allow_html=True)


def select_image() -> tuple[bytes | None, str]:
    """Section 1: upload an image or choose a sample. Returns (image bytes, name)."""
    st.subheader("1. Select an image")
    source = st.radio("Image source", ["Upload an image", "Use a sample image", "Camera"],
                      horizontal=True, label_visibility="collapsed")

    if source == "Camera":
        shot = st.camera_input("Take a clear plate photograph")
        return (shot.getvalue(), "capture.jpg") if shot else (None, "")

    if source == "Upload an image":
        uploaded = st.file_uploader("Upload a vehicle image", type=IMAGE_TYPES)
        if uploaded is None:
            return None, ""
        return uploaded.getvalue(), uploaded.name

    samples = sorted(p for p in SAMPLES_DIR.iterdir() if p.suffix.lower().lstrip(".") in IMAGE_TYPES)
    if not samples:
        st.info(f"Add images to {SAMPLES_DIR.relative_to(PROJECT_ROOT)} to use samples.")
        return None, ""
    selected = st.selectbox("Sample image", samples, format_func=lambda p: p.stem)
    return selected.read_bytes(), selected.name


def jpg_bytes(image: np.ndarray) -> bytes:
    """Encode an OpenCV image as JPEG bytes for a download button."""
    return cv2.imencode(".jpg", image)[1].tobytes()


def show_detection(result: dict, name: str) -> None:
    """Section 2: the input image next to the image with plates boxed."""
    st.subheader("2. Plate detection")
    left, right = st.columns(2)
    with left:
        label("Input image")
        st.image(result["image"], channels="BGR", width="stretch")
    with right:
        label("Detected plates")
        st.image(result["annotated"], channels="BGR", width="stretch")
        st.download_button("Download annotated image", jpg_bytes(result["annotated"]),
                           file_name=f"{name}_detected.jpg", mime="image/jpeg")

    plates = result["plates"]
    readable = sum(1 for plate in plates if plate["text"])
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Plates detected", len(plates))
    col_b.metric("Plates read", readable)
    col_c.metric("Processing time", f"{result['seconds']:.1f} s")


def show_plate_card(index: int, plate: dict, name: str) -> None:
    """One plate: cropped image, enhanced image (downloadable) and the plate number."""
    with st.container(border=True):
        crop_col, enhanced_col, text_col = st.columns([1, 1, 1.3], vertical_alignment="center")
        with crop_col:
            label(f"Plate {index} - cropped")
            st.image(plate["crop"], channels="BGR", width="stretch")
        with enhanced_col:
            label("Enhanced")
            st.image(plate["enhanced"], channels="BGR", width="stretch")
            st.download_button("Download enhanced plate", jpg_bytes(plate["enhanced"]), key=f"enhanced_{index}",
                               file_name=f"{name}_plate{index}_enhanced.jpg", mime="image/jpeg")
        with text_col:
            label("Plate number")
            st.markdown(f'<div class="plate-number">{plate["text"] or "-"}</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="details">Detection confidence: {plate["confidence"]:.0%}<br>'
                f'Reading confidence: {plate["ocr_confidence"]:.0%}</div>',
                unsafe_allow_html=True,
            )


def show_plates(plates: list[dict], name: str) -> None:
    """Section 3: read plates first; unreadable detections are tucked away below."""
    st.subheader("3. Plate numbers")
    numbered = list(enumerate(plates, start=1))
    readable = [(i, p) for i, p in numbered if p["text"]]
    unreadable = [(i, p) for i, p in numbered if not p["text"]]

    if not readable:
        st.info("Plates were detected but none could be read clearly. Try a closer or sharper image.")
    for index, plate in readable:
        show_plate_card(index, plate, name)

    if unreadable:
        with st.expander(f"Detections that could not be read ({len(unreadable)}) - marked orange in the image"):
            st.caption("These are usually plates that are too small or blurry, or areas that only look like a plate.")
            for index, plate in unreadable:
                show_plate_card(index, plate, name)


def show_how_it_works() -> None:
    """Shown before an image is chosen: the four steps of the system."""
    steps = [
        ("1. Upload", "Choose a vehicle photo or a sample image."),
        ("2. Detect", "YOLO11 finds every number plate in the image."),
        ("3. Crop", "Each plate is cut out and an enhanced copy is made."),
        ("4. Read", "Plate OCR extracts the plate number."),
    ]
    st.subheader("How it works")
    for column, (title, text) in zip(st.columns(4), steps):
        with column.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(text)


def main() -> None:
    st.caption("COMPUTER VISION PROJECT")
    st.title("Number Plate Detection")
    st.markdown('<p class="subtitle">Detect vehicle number plates, crop them and read the plate number. '
                "Built with YOLO11, plate OCR and OpenCV.</p>", unsafe_allow_html=True)

    with st.container(border=True):
        input_col, settings_col = st.columns([3, 1], gap="large")
        with input_col:
            image_bytes, filename = select_image()
        with settings_col:
            st.markdown("**Settings**")
            confidence = st.slider("Detection confidence", 0.10, 0.90, DEFAULT_CONFIDENCE, 0.05,
                                   help="Lower it if a plate is missed. Raise it if non-plate areas are boxed.")

    if image_bytes is None:
        show_how_it_works()
        show_footer()
        return

    with st.spinner("Detecting and reading number plates..."):
        result = process_image(image_bytes, confidence)

    name = re.sub(r"[^\w-]", "_", Path(filename).stem)
    st.divider()
    st.caption("Check each reading against the crop. Confidence scores do not establish accuracy.")
    show_detection(result, name)

    if not result["plates"]:
        st.warning("No number plate was found. Try a clearer image or lower the detection confidence.")
        show_footer()
        return

    st.divider()
    show_plates(result["plates"], name)
    show_footer()


def show_footer() -> None:
    st.divider()
    st.caption("Vehicle Number Plate Recognition System  |  YOLO11 + fast-plate-ocr + Streamlit")
    st.caption(
        "Developed by **Tuhid Khan**  |  "
        "[LinkedIn](https://www.linkedin.com/in/tuhid-khan/)  |  "
        "[GitHub repository](https://github.com/TuhidKhan/vehicle-number-plate-recognition)  |  [Back to portfolio](https://tuhidkhan.github.io/portfolio/)"
    )

if __name__ == "__main__":
    main()
