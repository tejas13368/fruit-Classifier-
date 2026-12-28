import json
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

BASE_DIR = Path(__file__).resolve().parent
CLASSES_PATH = BASE_DIR / "artifacts" / "class_names.json"

MODEL_ID = "google/siglip-base-patch16-224"
CONF_THRESHOLD = 0.80
MARGIN_THRESHOLD = 0.25

BENEFITS_NOTE = (
    "General Body Benefits: Provides general vitamins, minerals, dietary fiber, "
    "and hydration as part of a balanced diet (educational information only, "
    "not medical advice)."
)

FALLBACK_CLASSES = [
    "Apple Braeburn", "Apple Granny Smith", "Apricot", "Avocado", "Banana",
    "Blueberry", "Cactus fruit", "Cantaloupe", "Cherry", "Clementine",
    "Corn", "Cucumber Ripe", "Grape Blue", "Kiwi", "Lemon", "Limes",
    "Mango", "Onion White", "Orange", "Papaya", "Passion Fruit", "Peach",
    "Pear", "Pepper Green", "Pepper Red", "Pineapple", "Plum",
    "Pomegranate", "Potato Red", "Raspberry", "Strawberry", "Tomato",
    "Watermelon",
]


def load_classes() -> list[str]:
    if CLASSES_PATH.exists():
        data = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
        if isinstance(data, list) and data:
            return [str(x) for x in data]
    return FALLBACK_CLASSES


@st.cache_resource
def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID).to(device)
    model.eval()
    return processor, model, device


st.set_page_config(page_title="Fruit Classifier", layout="wide")
class_names = load_classes()
prompts = [f"a photo of a fresh {name}" for name in class_names]

if "unidentified" not in st.session_state:
    st.session_state.unidentified = []

st.title("Fruit Classifier, Body Benefits & Unidentified Tracker")
st.caption(
    f"Confidence threshold: {int(CONF_THRESHOLD * 100)}% | "
    f"Minimum top-1 vs top-2 gap: {int(MARGIN_THRESHOLD * 100)}%"
)
st.write(f"**Dataset Fruit / Item List ({len(class_names)}):** " + ", ".join(class_names))

left, right = st.columns([1, 1])
with left:
    uploaded = st.file_uploader("Upload Fruit Image", type=["jpg", "jpeg", "png", "webp"])
    note = st.text_input("Optional Label / Note", placeholder="e.g. sample 1")
    submit = st.button("Submit", type="primary")
    if uploaded is not None:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Preview", use_container_width=True)
    else:
        image = None

with right:
    status_box = st.empty()
    st.info(BENEFITS_NOTE)
    st.caption("Educational prototype only — not medical advice.")
    top5_box = st.empty()
    st.subheader("Unidentified Tracker")
    tracker_box = st.empty()

def render_tracker():
    if not st.session_state.unidentified:
        tracker_box.markdown("None yet.")
    else:
        tracker_box.markdown("\n".join(f"- {x}" for x in st.session_state.unidentified))

render_tracker()

if submit:
    if image is None:
        status_box.warning("Please upload an image first.")
    else:
        processor, model, device = load_model()
        inputs = processor(
            text=prompts,
            images=image,
            padding="max_length",
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            logits = model(**inputs).logits_per_image[0]
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

        order = np.argsort(probs)[::-1]
        top1_idx = int(order[0])
        top1_label = class_names[top1_idx]
        top1_conf = float(probs[top1_idx])
        top2_conf = float(probs[int(order[1])]) if len(order) > 1 else 0.0
        margin = top1_conf - top2_conf

        if top1_conf < CONF_THRESHOLD or margin < MARGIN_THRESHOLD:
            entry = f"{top1_label} ({top1_conf * 100:.1f}%, margin {margin * 100:+.1f}%)"
            if note.strip():
                entry += f" — {note.strip()}"
            st.session_state.unidentified.append(entry)
            status_box.error(
                f"**Unidentified** (closest: {top1_label}, {top1_conf * 100:.1f}%, "
                f"margin {margin * 100:+.1f}%)"
            )
        else:
            status_box.success(
                f"**{top1_label}** ({top1_conf * 100:.1f}% confidence, "
                f"{margin * 100:+.1f}% margin)"
            )

        top5_lines = [
            f"- {class_names[int(i)]}: {probs[int(i)] * 100:.1f}%"
            for i in order[:5]
        ]
        top5_box.markdown("**Top 5**\n" + "\n".join(top5_lines))
        render_tracker()
