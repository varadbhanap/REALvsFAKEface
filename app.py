import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json

# --- Page Configuration ---
st.set_page_config(
    page_title="NeuralScan | AI Image Detector", 
    page_icon="🎯", 
    layout="centered"
)

# --- Custom CSS for "Technical" Look ---
# FIXED: Changed 'unsafe_allow_globals' to 'unsafe_allow_html'
st.markdown("""
    <style>
    /* Main background and font */
    .stApp {
        background-color: #fcfcfc;
    }
    
    /* Global font styling */
    html, body, [class*="css"]  {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #1e1e1e;
    }

    /* Professional border boxes for metrics */
    div[data-testid="stMetricValue"] {
        font-size: 24px;
        color: #0047AB;
    }
    
    div[data-testid="metric-container"] {
        background-color: #ffffff;
        border: 1px solid #e0e0e0;
        padding: 15px;
        border-radius: 8px;
    }

    /* Style the header area */
    .main-header {
        font-size: 36px;
        font-weight: 700;
        color: #1a1a1a;
        margin-bottom: 5px;
    }
    
    .sub-header {
        font-size: 16px;
        color: #666666;
        margin-bottom: 30px;
        line-height: 1.5;
    }
    
    /* Clean Divider */
    hr {
        margin: 2em 0;
        border: 0;
        border-top: 1px solid #eeeeee;
    }
    </style>
    """, unsafe_allow_html=True)

# --- Header & Project Description ---
# FIXED: Changed 'unsafe_allow_globals' to 'unsafe_allow_html'
st.markdown('<div class="main-header">NeuralScan</div>', unsafe_allow_html=True)
st.markdown("""
    <div class="sub-header">
    An image forensics tool designed to differentiate between high-fidelity AI-generated imagery 
    and authentic photography. This system utilizes a Convolutional Neural Network (CNN) 
    to analyze pixel distributions and frequency artifacts invisible to the human eye.
    </div>
    """, unsafe_allow_html=True)

# --- 1. Load and Display Performance Metrics ---
try:
    with open('metrics.json', 'r') as f:
        metrics = json.load(f)
    
    m_col1, m_col2, m_col3 = st.columns(3)
    
    f1_score = metrics['macro avg']['f1-score'] * 100
    precision = metrics['macro avg']['precision'] * 100
    accuracy = metrics['accuracy'] * 100
    
    m_col1.metric("Accuracy", f"{accuracy:.2f}%")
    m_col2.metric("F1 Score", f"{f1_score:.2f}%")
    m_col3.metric("Precision", f"{precision:.2f}%")

except FileNotFoundError:
    st.info("System Status: Model metrics pending.")

st.markdown("---")

# --- 2. Load the Model ---
@st.cache_resource
def load_model():
    try:
        return tf.keras.models.load_model('ai_detector.h5')
    except OSError:
        return None

model = load_model()

if model is None:
    st.error("Engine Error: 'ai_detector.h5' not detected in the root directory.")
    st.stop()

# --- 3. Analysis Interface ---
st.subheader("Image Analysis")
uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"], label_visibility="collapsed")

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, use_container_width=True)
    
    with st.status("Performing forensic analysis...", expanded=True) as status:
        img_resized = image.resize((128, 128))
        img_array = np.array(img_resized) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        prediction = model.predict(img_array)[0][0]
        status.update(label="Analysis Complete", state="complete", expanded=False)

    res_col1, res_col2 = st.columns([2, 1])
    
    if prediction < 0.5:
        confidence = (1 - prediction) * 100
        res_col1.markdown("### Classification: **AI GENERATED**")
    else:
        confidence = prediction * 100
        res_col1.markdown("### Classification: **AUTHENTIC**")
        
    res_col2.metric(label="Confidence Level", value=f"{confidence:.1f}%")
    st.progress(int(confidence))
    
    st.caption("Note: Confidence scores represent the model's statistical certainty.")