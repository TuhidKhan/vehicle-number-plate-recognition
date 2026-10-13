# Vehicle Number Plate Recognition System

A Streamlit application that detects vehicle number plates in an image, crops and enhances each plate, and reads the plate number.

- **Detection:** YOLO11s fine-tuned for licence plates ([morsetechlab/yolov11-license-plate-detection](https://huggingface.co/morsetechlab/yolov11-license-plate-detection), AGPL-3.0). Pretrained, no training is performed.
- **Text extraction:** [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) (MIT), OCR models trained only on licence plates. Two models read every plate and the more confident reading is kept. Handles one-line and two-line plates from many countries.
- **Interface:** Streamlit.

## Problem statement

Manually checking vehicle number plates is slow and error prone. This system automates plate identification for use cases such as parking systems, toll booths, security gates and traffic monitoring.

## How it works

```
Load Image -> Detect Plates -> Crop Plate -> Read Text (2 OCR models) -> Display Output + Enhanced Plate
```

| Step | What happens | File |
|------|--------------|------|
| 1. Image input | Upload an image or choose a sample | `app.py` |
| 2. Plate detection | YOLO11 boxes every plate (image size 1280 so small plates are found) | `utils/detection_utils.py` |
| 3. Crop | Plate is cut out with a tight 4% border (the OCR models read tight crops best) | `utils/detection_utils.py` |
| 4. Text extraction | Two plate OCR models read the crop; the more confident reading is kept, and readings below 70% are marked unreadable | `utils/ocr_utils.py` |
| 5. Enhance | An upscaled, denoised, contrast boosted and sharpened copy of each plate is made for viewing and download | `utils/ocr_utils.py` |
| 6. Output display | Annotated image, cropped and enhanced plates, plate numbers | `app.py` |

### Accuracy

Measured on 21 plates from the sample images and test photos from Pakistan, India, Russia and Vietnam:

| | First version (EasyOCR) | Current version (2 plate OCR models) |
|---|---|---|
| Plates read exactly right | 8 of 16 tested | 21 of 21 |
| Wrong readings shown | several | 0 |
| Reading time per plate (CPU) | 3 to 5 s | under 0.1 s |

The YOLO11 detector also finds plates the previous YOLOv8 model missed, such as motorbike plates and plates further from the camera.

## Folder structure

```
computer vision project 1/
├── app.py                     Streamlit application
├── dataset/
│   └── input_images/          Sample vehicle images (sample_1 ... sample_6)
├── outputs/                   Results from earlier runs
├── utils/
│   ├── detection_utils.py     Plate detection, cropping and drawing
│   └── ocr_utils.py           Plate enhancement and text extraction
├── .streamlit/config.toml     Interface theme
├── plate_detector_yolo11s.pt  Detection model (downloaded automatically)
├── run_app.bat                Installs requirements and starts the app
├── requirements.txt
└── README.md
```

## Setup

Requires Python 3.10 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

## Run

Double-click `run_app.bat`, or run:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

`run_app.bat` installs any missing packages first, so a `ModuleNotFoundError` cannot happen. Always use `python -m streamlit` (not plain `streamlit`) so the app runs with the same Python the packages were installed into.

On the first run the detection model and the OCR models are downloaded automatically. Both are reused afterwards.

## Usage

1. **Select an image:** upload a vehicle photo, or choose a sample image.
2. **Plate detection:** the input image is shown next to the image with every plate boxed. Green boxes were read; orange boxes were too small or unclear. **Download annotated image** saves the boxed image.
3. **Plate numbers:** each plate is shown cropped, enhanced and with its plate number, detection confidence and reading confidence. **Download enhanced plate** saves the enhanced plate image.

If a plate is missed, open **Detection settings** and lower the minimum detection confidence.

## Changing the behaviour

All tunable values are at the top of each file, in the `Settings` block:

- `utils/detection_utils.py`: model, image size, default confidence, crop padding, box colours
- `utils/ocr_utils.py`: OCR models, minimum reading confidence, enhanced plate height

## Development plan

| Day | Task |
|-----|------|
| 1 | Setup and collect test images |
| 2 | Plate detection |
| 3 | OCR and user interface |
| 4 | Testing and demo |

## Limitations

- Plates smaller than about 30 pixels wide cannot be read reliably and are marked unreadable.
- Strongly angled, blurred or dirty plates reduce accuracy.
- The detector occasionally boxes plate-like areas such as tail lights; these show as unreadable.

## Possible enhancements

- Real time detection from a webcam or video
- Tracking plates across video frames to combine readings
