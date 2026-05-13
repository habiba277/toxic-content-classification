import streamlit as st
from PIL import Image
import os
import torch
import numpy as np
import joblib
from imagecaption import generate_caption
from inference import predict
from Database import save_result

from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration
)

from model import ToxicLSTM

@st.cache_resource
def load_caption_model():

    processor = BlipProcessor.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )

    model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )

    return processor, model

@st.cache_resource
def load_toxic_model():

    vocab = joblib.load("models/vocab.pkl")

    encoder = joblib.load(
        "models/label_encoder.pkl"
    )

    embedding_matrix = np.load(
    "models/embedding_matrix.npy"
    )

    model = ToxicLSTM(
        embedding_matrix=torch.tensor(
            embedding_matrix,
            dtype=torch.float
        ),
        hidden_dim=64,
        output_dim=len(encoder.classes_)
    )

    model.load_state_dict(
        torch.load("models/toxic_lstm2.pth")
    )

    model.eval()

    return model, vocab, encoder

st.title("Toxic Content Classification System")

caption_processor, caption_model = load_caption_model()

toxic_model, vocab, encoder = load_toxic_model()

# ---------------- TEXT ---------------- #

text_input = st.text_area(
    "Enter Text"
)

if st.button("Classify Text"):

    prediction = predict(text_input,
                        toxic_model,
                        vocab,
                        encoder
                    )

    st.write("Prediction:", prediction)

    save_result(
        text_input,
        None,
        prediction
    )


# ---------------- IMAGE ---------------- #

uploaded_file = st.file_uploader(
    "Upload Image",
    type=["jpg", "png", "jpeg"]
)

if uploaded_file is not None:

    image_path = os.path.join(
        "uploads",
        uploaded_file.name
    )

    with open(image_path, "wb") as f:

        f.write(uploaded_file.getbuffer())

    image = Image.open(image_path)

    st.image(image)

    if st.button("Generate Caption & Classify"):

        caption = generate_caption(
        image_path,
        caption_processor,
        caption_model
    )

        prediction = predict(caption,
                            toxic_model,
                            vocab,
                            encoder
                        )

        st.write("Caption:", caption)

        st.write("Prediction:", prediction)

        save_result(
            None,
            caption,
            prediction
        )