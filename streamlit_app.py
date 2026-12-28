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

BENEFITS_BY_CLASS = {
    "Apple Braeburn": "Supports digestion with soluble fiber (pectin) and provides polyphenols and vitamin C.",
    "Apple Granny Smith": "Tart, lower-sugar apple rich in dietary fiber and antioxidants for gut and metabolic support.",
    "Apricot": "Provides beta-carotene (vitamin A precursor), potassium, and hydration for skin and eye health.",
    "Avocado": "Supplies monounsaturated fats, fiber, folate, and potassium for satiety and nutrient absorption.",
    "Banana": "Quick energy source with potassium, vitamin B6, and resistant starch (especially when slightly green).",
    "Blueberry": "Packed with anthocyanins and vitamin C to help counter oxidative stress.",
    "Cactus fruit": "Hydrating prickly pear option offering fiber, magnesium, and betalain antioxidants.",
    "Cantaloupe": "High-water melon with beta-carotene and vitamin C for hydration and immune support.",
    "Cherry": "Offers polyphenols, potassium, and vitamin C to support recovery after physical activity.",
    "Clementine": "Easy-peel citrus providing vitamin C, hesperidin, and hydration.",
    "Corn": "Provides insoluble fiber, carotenoids (lutein/zeaxanthin), and steady carbohydrate energy.",
    "Cucumber Ripe": "Mostly water with electrolytes and silica for light hydration.",
    "Grape Blue": "Contains resveratrol/anthocyanins and polyphenols alongside hydration.",
    "Kiwi": "High in vitamin C, vitamin K, and actinidin enzyme to aid protein digestion.",
    "Lemon": "Rich in vitamin C and citric acid; typically used for flavor, dressings, and hydration.",
    "Limes": "Provides vitamin C and citrus flavonoids for culinary acid balance and hydration.",
    "Mango": "Supplies vitamins A and C, folate, and polyphenols for immune and skin support.",
    "Onion White": "Culinary allium with quercetin and prebiotic fibers that support gut microbes.",
    "Orange": "Classic source of vitamin C, folate, and soluble fiber.",
    "Papaya": "Provides vitamin C, carotenoids, and papain enzyme to support digestion.",
    "Passion Fruit": "High-fiber pulp with vitamin C and polyphenols.",
    "Peach": "Hydrating stone fruit with vitamin C, beta-carotene, and gentle fiber.",
    "Pear": "Gentle soluble fiber and hydration to support regularity.",
    "Pepper Green": "Crisp, lower-sugar vegetable with vitamin C and carotenoids.",
    "Pepper Red": "Very high in vitamin C and capsanthin/beta-carotene antioxidants.",
    "Pineapple": "Provides vitamin C, manganese, and bromelain enzyme.",
    "Plum": "Offers polyphenols, sorbitol/fiber for digestion, and vitamin K.",
    "Pomegranate": "Rich in punicalagins/ellagitannins and polyphenols for antioxidant support.",
    "Potato Red": "Provides potassium, vitamin B6, and resistant starch (cooled) for sustained energy.",
    "Raspberry": "Very high fiber-to-sugar ratio with ellagitannins and vitamin C.",
    "Strawberry": "Low-calorie berry high in vitamin C, manganese, and polyphenols.",
    "Tomato": "Provides lycopene (especially when cooked with a little oil), potassium, and vitamin C.",
    "Watermelon": "High-water hydration with citrulline and lycopene.",
}

BENEFITS_MAP = {k.strip().lower(): v for k, v in BENEFITS_BY_CLASS.items()}
FALLBACK_CLASSES = list(BENEFITS_BY_CLASS.keys())


def load_classes() -> list[str]:
    if CLASSES_PATH.exists():
        data = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
        if isinstance(data, list) and data:
            return [str(x) for x in data]
    return FALLBACK_CLASSES


def get_benefits(label: str | None) -> str:
    if not label:
        return BENEFITS_NOTE
    detail = BENEFITS_MAP.get(label.strip().lower())
    if not detail:
        return BENEFITS_NOTE
    return (
        f"{label} — Body Benefits: {detail} "
        "(Educational information only, not medical advice.)"
    )


@st.cache_resource
def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID).to(device)
    model.eval()
    return processor, model, device


st.set_page_config(page_title="Fruit Classifier", layout="wide")

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 96%;
        }

        html, body, [class*="css"], .stMarkdown, .stText, p, li {
            font-size: 19px !important;
            line-height: 1.55 !important;
        }

        h1 {
            font-size: 2.6rem !important;
            font-weight: 700 !important;
            margin-bottom: 0.4rem !important;
        }
        h2, .stSubheader, [data-testid="stHeading"] h3 {
            font-size: 1.75rem !important;
            margin-top: 1.2rem !important;
        }

        .stCaption, [data-testid="stCaptionContainer"] {
            font-size: 1.05rem !important;
        }

        .stButton > button {
            font-size: 1.2rem !important;
            font-weight: 600 !important;
            padding: 0.75rem 1.8rem !important;
            border-radius: 10px !important;
        }

        .stTextInput input {
            font-size: 1.15rem !important;
            padding: 0.65rem 0.9rem !important;
        }
        .stTextInput label, .stFileUploader label {
            font-size: 1.15rem !important;
            font-weight: 600 !important;
        }
        [data-testid="stFileUploaderDropzone"] {
            padding: 1.35rem !important;
        }

        [data-testid="stAlert"] p {
            font-size: 1.2rem !important;
            line-height: 1.5 !important;
        }

        [data-testid="stImage"] img {
            border-radius: 12px;
            max-height: 360px;
            width: auto !important;
            object-fit: contain;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

class_names = load_classes()
prompts = [f"a photo of a fresh {name}" for name in class_names]

if "unidentified" not in st.session_state:
    st.session_state.unidentified = []
if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

st.title("Fruit Classifier, Body Benefits & Unidentified Tracker")
st.caption(
    f"Confidence threshold: {int(CONF_THRESHOLD * 100)}% | "
    f"Minimum top-1 vs top-2 gap: {int(MARGIN_THRESHOLD * 100)}%"
)
st.write(f"**Dataset Fruit / Item List ({len(class_names)}):** " + ", ".join(class_names))

left, right = st.columns([1.05, 1], gap="large")
with left:
    uploaded = st.file_uploader("Upload Fruit Image", type=["jpg", "jpeg", "png", "webp"])
    note = st.text_input("Optional Label / Note", placeholder="e.g. sample 1")
    submit = st.button("Submit", type="primary")
    if uploaded is not None:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Preview", width=360)
    else:
        image = None

with right:
    status_box = st.empty()
    benefits_box = st.empty()
    disclaimer_box = st.empty()
    top5_box = st.empty()
    st.subheader("Unidentified Tracker")
    tracker_box = st.empty()


def render_tracker():
    if not st.session_state.unidentified:
        tracker_box.markdown("None yet.")
    else:
        tracker_box.markdown("\n".join(f"- {x}" for x in st.session_state.unidentified))


def render_prediction():
    pred = st.session_state.last_prediction
    if not pred:
        return
    if pred["ok"]:
        status_box.success(pred["status"])
    else:
        status_box.error(pred["status"])
    benefits_box.info(pred["benefit"])
    disclaimer_box.caption("Educational prototype only — not medical advice.")
    top5_box.markdown("**Top 5**\n" + "\n".join(pred["top5"]))


render_tracker()
render_prediction()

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

        top5_lines = [
            f"- {class_names[int(i)]}: {probs[int(i)] * 100:.1f}%"
            for i in order[:5]
        ]

        if top1_conf < CONF_THRESHOLD or margin < MARGIN_THRESHOLD:
            entry = f"{top1_label} ({top1_conf * 100:.1f}%, margin {margin * 100:+.1f}%)"
            if note.strip():
                entry += f" — {note.strip()}"
            st.session_state.unidentified.append(entry)
            st.session_state.last_prediction = {
                "label": top1_label,
                "ok": False,
                "status": (
                    f"**Unidentified** (closest: {top1_label}, {top1_conf * 100:.1f}%, "
                    f"margin {margin * 100:+.1f}%)"
                ),
                "benefit": get_benefits(top1_label),
                "top5": top5_lines,
            }
        else:
            st.session_state.last_prediction = {
                "label": top1_label,
                "ok": True,
                "status": (
                    f"**{top1_label}** ({top1_conf * 100:.1f}% confidence, "
                    f"{margin * 100:+.1f}% margin)"
                ),
                "benefit": get_benefits(top1_label),
                "top5": top5_lines,
            }

        render_prediction()
        render_tracker()

with st.expander("View All 33 Body Benefits"):
    for name in class_names:
        st.markdown(f"- {get_benefits(name)}")
