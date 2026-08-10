import streamlit as st
import numpy as np
import tensorflow as tf
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences
import re
import string

# Load the saved model and tokenizer
@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model('best_model.h5')
    with open('tokenizer.pkl', 'rb') as handle:
        tokenizer = pickle.load(handle)
    return model, tokenizer

model, tokenizer = load_assets()

# Duplicate your notebook preprocessing function
def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

# Streamlit Interface
st.title("Hate Speech Detection App")
st.write("Enter text below to check for hate speech or offensive language.")

user_input = st.text_area("Text to analyze:", "")

if st.button("Predict"):
    if user_input:
        # Preprocess and Pad
        cleaned_text = preprocess_text(user_input)
        seq = tokenizer.texts_to_sequences([cleaned_text])
        padded = pad_sequences(seq, maxlen=50, padding='post', truncating='post')
        
        # Predict
        prediction = model.predict(padded)
        class_idx = np.argmax(prediction, axis=1)[0]
        
        # Output
        classes = {0: "Hate Speech", 1: "Offensive Language", 2: "Neither"}
        st.success(f"Prediction: **{classes[class_idx]}**")
    else:
        st.warning("Please enter some text.")