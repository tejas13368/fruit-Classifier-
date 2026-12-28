import json
import os
import urllib.request
from pathlib import Path

import keras
import streamlit as st
from keras import layers

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
CLASSES_PATH = ARTIFACTS_DIR / "class_names.json"
WEIGHTS_PATH = ARTIFACTS_DIR / "model.weights.h5"
ROOT_WEIGHTS_PATH = BASE_DIR / "model.weights.h5"


def _get_weights_url() -> str:
    env_url = os.environ.get("WEIGHTS_DOWNLOAD_URL", "").strip()
    if env_url:
        return env_url
    try:
        return str(st.secrets.get("WEIGHTS_DOWNLOAD_URL", "")).strip()
    except Exception:
        return ""


def ensure_weights_file() -> Path:
    for candidate in (WEIGHTS_PATH, ROOT_WEIGHTS_PATH):
        if candidate.exists() and candidate.stat().st_size > 0:
            return candidate

    url = _get_weights_url()
    if not url:
        raise FileNotFoundError(
            "Missing model.weights.h5 (checked artifacts/model.weights.h5 and repo root). "
            "Commit it or set WEIGHTS_DOWNLOAD_URL."
        )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = ARTIFACTS_DIR / ".model.weights.h5.part"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "fruit-classifier/1.0"})
        with st.spinner("Downloading model weights..."):
            with urllib.request.urlopen(req, timeout=180) as resp, tmp_path.open("wb") as out:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
        if tmp_path.stat().st_size < 1024:
            raise RuntimeError("Downloaded weights file is too small or empty.")
        os.replace(tmp_path, WEIGHTS_PATH)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return WEIGHTS_PATH


def build_model(num_classes: int = 33, img_size: int = 224) -> keras.Model:
    inputs = keras.Input(shape=(img_size, img_size, 3), name="input_layer")
    x = keras.applications.mobilenet_v2.preprocess_input(inputs)
    backbone = keras.applications.MobileNetV2(
        include_top=False,
        weights=None,
        input_shape=(img_size, img_size, 3),
        pooling="avg",
    )
    x = backbone(x, training=False)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return keras.Model(inputs, outputs, name="fruit_mobilenetv2")


@st.cache_resource
def load_weights_classifier():
    if not CLASSES_PATH.exists():
        raise FileNotFoundError("Missing artifacts/class_names.json.")

    class_names = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
    if not isinstance(class_names, list) or not class_names:
        raise ValueError("artifacts/class_names.json must be a non-empty JSON list.")

    weights_path = ensure_weights_file()
    model = build_model(num_classes=len(class_names), img_size=224)
    model.load_weights(weights_path)
    return model, class_names, 224, 224, False, 1.0
