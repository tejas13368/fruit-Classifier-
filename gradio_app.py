import json
from pathlib import Path

import gradio as gr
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

device = "cuda" if torch.cuda.is_available() else "cpu"
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModel.from_pretrained(MODEL_ID).to(device)
model.eval()


def load_classes() -> list[str]:
    if CLASSES_PATH.exists():
        data = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
        if isinstance(data, list) and data:
            return [str(x) for x in data]
    return [
        "Apple Braeburn", "Apple Granny Smith", "Apricot", "Avocado", "Banana",
        "Blueberry", "Cactus fruit", "Cantaloupe", "Cherry", "Clementine",
        "Corn", "Cucumber Ripe", "Grape Blue", "Kiwi", "Lemon", "Limes",
        "Mango", "Onion White", "Orange", "Papaya", "Passion Fruit", "Peach",
        "Pear", "Pepper Green", "Pepper Red", "Pineapple", "Plum",
        "Pomegranate", "Potato Red", "Raspberry", "Strawberry", "Tomato",
        "Watermelon",
    ]


CLASS_NAMES = load_classes()
PROMPTS = [f"a photo of a fresh {name}" for name in CLASS_NAMES]


def format_unidentified(items: list[str]) -> str:
    if not items:
        return "None yet."
    return "\n".join(f"- {item}" for item in items)


def classify_image(image: Image.Image | None, note: str, unidentified_log: list[str]):
    if image is None:
        return (
            "Please upload an image first.",
            BENEFITS_NOTE,
            "",
            format_unidentified(unidentified_log),
            unidentified_log,
        )

    inputs = processor(
        text=PROMPTS,
        images=image.convert("RGB"),
        padding="max_length",
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits_per_image[0]
        probs = torch.softmax(logits, dim=-1).cpu()

    top_probs, top_indices = torch.topk(probs, k=min(5, len(CLASS_NAMES)))
    top1_label = CLASS_NAMES[top_indices[0].item()]
    top1_conf = float(top_probs[0].item())
    top2_conf = float(top_probs[1].item()) if len(top_probs) > 1 else 0.0
    margin = top1_conf - top2_conf

    top5_lines = "\n".join(
        f"- {CLASS_NAMES[idx.item()]}: {prob.item() * 100:.1f}%"
        for prob, idx in zip(top_probs, top_indices)
    )

    updated_log = list(unidentified_log)
    if top1_conf < CONF_THRESHOLD or margin < MARGIN_THRESHOLD:
        entry = f"{top1_label} ({top1_conf * 100:.1f}%, margin {margin * 100:+.1f}%)"
        if note.strip():
            entry += f" — {note.strip()}"
        updated_log.append(entry)
        status_md = (
            f"**Unidentified** (closest: {top1_label}, {top1_conf * 100:.1f}% "
            f"confidence, {margin * 100:+.1f}% margin)"
        )
    else:
        status_md = (
            f"**{top1_label}** ({top1_conf * 100:.1f}% confidence, "
            f"{margin * 100:+.1f}% margin)"
        )

    return (
        status_md,
        BENEFITS_NOTE,
        top5_lines,
        format_unidentified(updated_log),
        updated_log,
    )


class_list_text = ", ".join(CLASS_NAMES)

with gr.Blocks(theme=gr.themes.Base()) as demo:
    gr.Markdown("# Fruit Classifier, Body Benefits & Unidentified Tracker")
    gr.Markdown(
        f"Confidence threshold: **{int(CONF_THRESHOLD * 100)}%** | "
        f"Minimum top-1 vs top-2 gap: **{int(MARGIN_THRESHOLD * 100)}%**"
    )
    gr.Markdown(f"**Dataset Fruit / Item List ({len(CLASS_NAMES)}):** {class_list_text}")

    submit_btn = gr.Button("Submit", variant="primary")

    with gr.Row():
        image_input = gr.Image(type="pil", label="Upload Fruit Image")
        with gr.Column():
            prediction_out = gr.Markdown("Upload an image and click Submit.")
            benefits_out = gr.Markdown(BENEFITS_NOTE)
            gr.Markdown("*Educational prototype only — not medical advice.*")
            top5_out = gr.Markdown("")
            unidentified_out = gr.Markdown("None yet.")

    note_input = gr.Textbox(label="Optional Label / Note", placeholder="e.g. sample 1")
    unidentified_state = gr.State([])

    submit_btn.click(
        fn=classify_image,
        inputs=[image_input, note_input, unidentified_state],
        outputs=[prediction_out, benefits_out, top5_out, unidentified_out, unidentified_state],
    )

if __name__ == "__main__":
    demo.launch()
