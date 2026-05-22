"""FastAPI backend for coffee leaf disease detection and segmentation."""

from pathlib import Path
import base64
import io
import os
import logging

import albumentations as A
import numpy as np
import segmentation_models_pytorch as smp
import torch
from albumentations.pytorch import ToTensorV2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
from ultralytics import YOLO
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Coffee Leaf Disease API", version="1.0.0")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins; restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 5
IMG_SIZE = 512

CLASS_NAMES = ["background", "miner", "rust", "phoma", "cercospora"]
DETECT_NAMES = ["cercospora", "miner", "phoma", "rust"]

BRACOL_DETECT_NAMES = ["cercospora", "miner", "phoma", "rust"]
KAGGLE_DETECT_NAMES = ["miner", "rust", "phoma", "cercospora"]

PALETTE = {
    0: [0, 0, 0, 0],
    1: [255, 100, 0,   180],
    2: [0, 200, 80, 180],
    3: [0, 120, 255, 180],
    4: [200, 0, 200, 180],
}

# Load paths from environment variables
SEG_WEIGHTS         = os.getenv("SEG_WEIGHTS", "best_coffee_model.pth")
YOLO_BRACOL_WEIGHTS = os.getenv("YOLO_BRACOL_WEIGHTS", "yolo_bracol/weights/best.pt")
YOLO_KAGGLE_WEIGHTS = os.getenv("YOLO_KAGGLE_WEIGHTS", "yolo_kaggle/weights/best.pt")
YOLO_IMGSZ = 640

logger.info(f"Device: {DEVICE}")
logger.info(f"SEG_WEIGHTS: {SEG_WEIGHTS}")
logger.info(f"YOLO_BRACOL_WEIGHTS: {YOLO_BRACOL_WEIGHTS}")
logger.info(f"YOLO_KAGGLE_WEIGHTS: {YOLO_KAGGLE_WEIGHTS}")


def load_seg_model():
    """Load UNet segmentation model with error handling."""
    try:
        model = smp.Unet(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=3,
            classes=NUM_CLASSES,
        )
        if Path(SEG_WEIGHTS).exists():
            logger.info(f"Loading segmentation weights from {SEG_WEIGHTS}")
            state = torch.load(SEG_WEIGHTS, map_location=DEVICE)
            if any(k.startswith("module.") for k in state):
                state = {k.replace("module.", ""): v for k, v in state.items()}
            model.load_state_dict(state)
        else:
            logger.warning(f"SEG_WEIGHTS file not found at {SEG_WEIGHTS}")
        model.to(DEVICE).eval()
        return model
    except Exception as e:
        logger.error(f"Failed to load segmentation model: {e}")
        raise


def load_yolo_kaggle_model():
    """Load YOLO Kaggle model (Rust/Phoma/Cercospora detector) with error handling."""
    try:
        if Path(YOLO_KAGGLE_WEIGHTS).exists():
            logger.info(f"Loading YOLO Kaggle weights from {YOLO_KAGGLE_WEIGHTS}")
            return YOLO(YOLO_KAGGLE_WEIGHTS)
        else:
            logger.warning(f"YOLO_KAGGLE_WEIGHTS not found at {YOLO_KAGGLE_WEIGHTS}, using pretrained")
            return YOLO("yolov8n.pt")
    except Exception as e:
        logger.error(f"Failed to load YOLO Kaggle model: {e}")
        raise


def load_yolo_bracol_model():
    """Load YOLO BRACOL model (Miner specialist detector) with error handling."""
    try:
        if Path(YOLO_BRACOL_WEIGHTS).exists():
            logger.info(f"Loading YOLO BRACOL weights from {YOLO_BRACOL_WEIGHTS}")
            return YOLO(YOLO_BRACOL_WEIGHTS)
        else:
            logger.warning(f"YOLO_BRACOL_WEIGHTS not found at {YOLO_BRACOL_WEIGHTS}, using pretrained")
            return YOLO("yolov8n.pt")
    except Exception as e:
        logger.error(f"Failed to load YOLO BRACOL model: {e}")
        raise


# Load models at startup
try:
    logger.info("Loading models...")
    seg_model = load_seg_model()
    yolo_model_kaggle = load_yolo_kaggle_model()
    yolo_model_bracol = load_yolo_bracol_model()
    logger.info("All models loaded successfully")
except Exception as e:
    logger.error(f"Failed to load models at startup: {e}")
    raise

transform = A.Compose(
    [
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ]
)

def read_image(data: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(data)).convert("RGB")
    return np.array(img)


def ndarray_to_b64(arr: np.ndarray) -> str:
    img = Image.fromarray(arr.astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def run_segmentation(img_np: np.ndarray):
    """Return (pred_full, rgba_mask, coverage, detected_diseases, is_healthy).
    
    Uses YOLO to crop the leaf region before running UNet, so background
    pixels (floor, table) are never labelled as disease classes.
    """
    orig_h, orig_w = img_np.shape[:2]

    # ── Step 1: YOLO crop — find the leaf region ──────────────────────────────
    yolo_results = yolo_model_kaggle.predict(img_np, imgsz=512, conf=0.1, verbose=False)

    if yolo_results and yolo_results[0].boxes is not None and len(yolo_results[0].boxes) > 0:
        boxes = yolo_results[0].boxes.xyxy.cpu().numpy()
        x1 = max(0,       int(boxes[:, 0].min()) - 30)
        y1 = max(0,       int(boxes[:, 1].min()) - 30)
        x2 = min(orig_w,  int(boxes[:, 2].max()) + 30)
        y2 = min(orig_h,  int(boxes[:, 3].max()) + 30)
        leaf_crop    = img_np[y1:y2, x1:x2]
        used_crop    = True
    else:
        leaf_crop = img_np
        x1, y1, x2, y2 = 0, 0, orig_w, orig_h
        used_crop = False

    # ── Step 2: UNet on the cropped region only ───────────────────────────────
    augmented = transform(image=leaf_crop)
    tensor    = augmented["image"].unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = seg_model(tensor)
        probs  = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

    bg_probs         = probs[0]
    disease_probs    = probs[1:]
    max_disease_prob = np.max(disease_probs, axis=0)
    max_disease_idx  = np.argmax(disease_probs, axis=0) + 1

    threshold = 0.35
    pred_crop = np.where(
        (max_disease_prob > bg_probs) & (max_disease_prob > threshold),
        max_disease_idx, 0
    ).astype(np.uint8)

    # ── Step 3: Place crop result back onto full-size canvas ──────────────────
    pred_full = np.zeros((orig_h, orig_w), dtype=np.uint8)  # all background
    crop_h, crop_w = y2 - y1, x2 - x1
    pred_resized = np.array(
        Image.fromarray(pred_crop).resize((crop_w, crop_h), Image.NEAREST)
    )
    pred_full[y1:y2, x1:x2] = pred_resized

    # ── Step 4: RGBA overlay on full canvas ───────────────────────────────────
    rgba = np.zeros((orig_h, orig_w, 4), dtype=np.uint8)
    for cls_id, colour in PALETTE.items():
        rgba[pred_full == cls_id] = colour

    # ── Step 5: Coverage computed over crop area only (not full canvas) ───────
    # Using full canvas would inflate background % due to the padded black area
    pred_for_coverage = pred_resized if used_crop else pred_full
    total    = pred_for_coverage.size
    coverage = {
        CLASS_NAMES[i]: round(float((pred_for_coverage == i).sum()) / total * 100, 2)
        for i in range(NUM_CLASSES)
    }

    # ── Step 6: Detect diseases above per-class thresholds ───────────────────
    detected = []
    for name, pct in coverage.items():
        if name == "background":
            continue
        thresh = 15.0 if name == "miner" else 0.1
        if pct > thresh:
            detected.append(name)

    is_healthy = len(detected) == 0
    return pred_full, rgba, coverage, detected, is_healthy


def run_detection(img_np: np.ndarray, conf: float = 0.25):
    """Run detection using ensemble of two YOLO models.
    
    Returns boxes with consistent class_id mapping:
    0=background, 1=miner, 2=rust, 3=phoma, 4=cercospora
    """
    # Use BRACOL for Miner detection — cleaner boxes
    bracol_results = yolo_model_bracol.predict(img_np, imgsz=640, conf=conf, verbose=False)
    
    # Use Kaggle model for Rust, Phoma, Cercospora — agrees with UNet domain
    kaggle_results = yolo_model_kaggle.predict(img_np, imgsz=512, conf=conf, verbose=False)
    
    # Class ID mapping for consistent output
    BRACOL_TO_STANDARD = {"cercospora": 4, "miner": 1, "phoma": 3, "rust": 2}
    KAGGLE_TO_STANDARD = {"miner": 1, "rust": 2, "phoma": 3, "cercospora": 4}
    
    boxes = []
    
    # Take Miner boxes from BRACOL only
    if bracol_results and bracol_results[0].boxes is not None:
        for box in bracol_results[0].boxes:
            cls_idx = int(box.cls[0])
            cls_name = BRACOL_DETECT_NAMES[cls_idx]
            if cls_name == "miner":
                boxes.append({
                    "class_id"  : BRACOL_TO_STANDARD[cls_name],
                    "class_name": cls_name,
                    "confidence": round(float(box.conf[0]), 4),
                    "bbox"      : [round(v, 1) for v in box.xyxy[0].cpu().numpy().tolist()],
                })
    
    # Take Rust, Phoma, Cercospora from Kaggle model
    if kaggle_results and kaggle_results[0].boxes is not None:
        for box in kaggle_results[0].boxes:
            cls_idx = int(box.cls[0])
            cls_name = KAGGLE_DETECT_NAMES[cls_idx]
            if cls_name != "miner":
                boxes.append({
                    "class_id"  : KAGGLE_TO_STANDARD[cls_name],
                    "class_name": cls_name,
                    "confidence": round(float(box.conf[0]), 4),
                    "bbox"      : [round(v, 1) for v in box.xyxy[0].cpu().numpy().tolist()],
                })
    
    return boxes


@app.get("/")
def root():
    return {"message": "Coffee Leaf Disease API", "status": "running"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": str(DEVICE),
        "seg_ready": Path(SEG_WEIGHTS).exists(),
        "yolo_bracol_ready": Path(YOLO_BRACOL_WEIGHTS).exists(),
        "yolo_kaggle_ready": Path(YOLO_KAGGLE_WEIGHTS).exists(),
    }


@app.post("/predict/segmentation")
async def predict_segmentation(file: UploadFile = File(...)):
    """Returns coloured segmentation mask + class coverage percentages."""
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "File must be an image")

    img_np = read_image(await file.read())
    _, rgba_mask, coverage, detected, is_healthy = run_segmentation(img_np)

    return JSONResponse(
        {
            "mask_b64": ndarray_to_b64(rgba_mask),
            "coverage": coverage,
            "diseases_found": detected,
            "is_healthy": is_healthy,
            "image_size": {"width": img_np.shape[1], "height": img_np.shape[0]},
        }
    )


@app.post("/predict/detection")
async def predict_detection(file: UploadFile = File(...), conf: float = 0.25):
    """Returns bounding boxes for detected disease regions."""
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "File must be an image")

    img_np = read_image(await file.read())
    boxes = run_detection(img_np, conf=conf)

    return JSONResponse(
        {
            "boxes": boxes,
            "total_detections": len(boxes),
            "diseases_found": list({b["class_name"] for b in boxes}),
            "image_size": {"width": img_np.shape[1], "height": img_np.shape[0]},
        }
    )


@app.post("/predict/combined")
async def predict_combined(file: UploadFile = File(...), conf: float = 0.25):
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "File must be an image")

    img_np = read_image(await file.read())

    _, rgba_mask, coverage, seg_diseases, _ = run_segmentation(img_np)
    boxes = run_detection(img_np, conf=conf)

    det_diseases       = list({b["class_name"] for b in boxes})
    yolo_found_nothing = len(boxes) == 0
    unet_found_spots   = any(d in ["rust", "phoma", "cercospora"] for d in seg_diseases)
    yolo_found_miner   = "miner" in det_diseases


    if "miner" in seg_diseases and not yolo_found_miner:
        coverage["background"] = round(coverage["background"] + coverage["miner"], 2)
        coverage["miner"]      = 0.0
        seg_diseases.remove("miner")


    combined_is_healthy = len(seg_diseases) == 0

    # If completely healthy, clean up the mask and coverage
    if combined_is_healthy:
        coverage  = {k: (100.0 if k == "background" else 0.0) for k in coverage}
        rgba_mask = np.zeros_like(rgba_mask)

    return JSONResponse({
        "segmentation": {
            "mask_b64"      : ndarray_to_b64(rgba_mask),
            "coverage"      : coverage,
            "diseases_found": seg_diseases,
            "is_healthy"    : combined_is_healthy,
        },
        "detection": {
            "boxes"           : boxes,
            "total_detections": len(boxes),
            "diseases_found"  : det_diseases,
        },
        "is_healthy": combined_is_healthy,
        "image_size": {"width": img_np.shape[1], "height": img_np.shape[0]},
    })