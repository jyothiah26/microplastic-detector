"""
Demo app: upload an image -> Contaminated / Non-contaminated + plastic type
Needs best_model.keras and plastic_type.keras in the same folder.
"""
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

IMG_SIZE = (128, 128)
TYPE_SIZE = (224, 224)
CLASS_NAMES = ["contaminated", "non_contaminated"]
TYPE_NAMES = ["ABS", "Nylon", "PE", "PET", "PS", "PVC"]

st.set_page_config(page_title="Microplastic Detector", page_icon="🔬")
st.title("🔬 Microplastic Contamination Detector")
st.write("Upload an image. The model says whether it is contaminated and, if so, the likely plastic type.")


@st.cache_resource
def load_models():
    return (tf.keras.models.load_model("best_model.keras"),
            tf.keras.models.load_model("plastic_type.keras"))


try:
    model, type_model = load_models()
except Exception as e:
    st.error(f"Could not load the models: {e}")
    st.stop()


def prepare(img, size):
    return np.expand_dims(np.array(img.resize(size), dtype="float32"), 0)


file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if file is not None:
    img = Image.open(file).convert("RGB")
    st.image(img, caption="Uploaded image", use_container_width=True)

    prob = float(model.predict(prepare(img, IMG_SIZE), verbose=0)[0][0])
    label = CLASS_NAMES[int(prob > 0.5)]
    confidence = prob if prob > 0.5 else 1 - prob

    if label == "contaminated":
        st.error(f"⚠️ CONTAMINATED  (confidence {confidence:.0%})")
        scores = type_model.predict(prepare(img, TYPE_SIZE), verbose=0)[0]
        best = int(np.argmax(scores))
        st.subheader(f"Likely plastic type: {TYPE_NAMES[best]} ({scores[best]:.0%})")
        
    else:
        st.success(f"✅ NON-CONTAMINATED  (confidence {confidence:.0%})")

    st.caption("Plastic type is valid only for Nile Red stained fluorescence images.")