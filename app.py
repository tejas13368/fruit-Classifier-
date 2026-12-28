from model_builder import load_weights_classifier

# Inside main app flow:
try:
    model, class_names, img_h, img_w, needs_mobilenet_norm, temperature = load_weights_classifier()
except Exception as exc:
    st.error(str(exc))
    st.stop()
