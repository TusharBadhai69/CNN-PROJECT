import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="Fruit & Veg Classifier", page_icon="🍎")
st.title("🍎 Fruits & Vegetables Image Classifier")
st.write("Upload an image to classify it using our trained CNN model.")


st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] > .main .block-container {
        background-color: rgba(255, 255, 255, 0.85);
        padding: 2rem;
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model("fruit_cnn_model.keras")
    with open("classes.json") as f:
        classes = json.load(f)
    return model, classes

model, class_names = load_assets()

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", width=300)

    # Preprocess image(128x128)
    img_resized = image.resize((128, 128))
    img_array = np.expand_dims(np.array(img_resized), axis=0)

    predictions = model.predict(img_array)[0]
    predicted_index = int(np.argmax(predictions))
    confidence = float(predictions[predicted_index]) * 100

    st.success(f"**Prediction:** {class_names[predicted_index].title()} ({confidence:.2f}% confidence)")

    # Show probability
    st.subheader("Class Probabilities")
    chart_data = {name.title(): float(prob) for name, prob in zip(class_names, predictions)}
    st.bar_chart(chart_data)