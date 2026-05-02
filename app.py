import streamlit as st
import cupy as cp
import cv2
import numpy as np
from PIL import Image
from preprocessing import preprocess_image
from model_logic import CNNLayerLogic

st.set_page_config(page_title="Traffic Sign Recognition", page_icon="🚦")
st.title("🚦 Traffic Sign Recognition (Custom CNN)")
st.write("This model is built from scratch using CuPy for GPU Acceleration.")

@st.cache_resource
def load_custom_model():
    cnn = CNNLayerLogic(filter_size=3)
    return cnn

cnn_model = load_custom_model()

uploaded_file = st.file_uploader("Upload a traffic sign image...", type=["jpg", "png", "ppm"])

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    
    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption='Uploaded Image', width=300)
    st.write("⏳ Analyzing...")
    
    img_resized = cv2.resize(img, (32, 32))
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    equ = cv2.equalizeHist(gray)
    normalized_img = equ / 255.0
    
    gpu_img = cp.array(normalized_img)
    
    conv_out = cnn_model.convolution(gpu_img)
    relu_out = cnn_model.relu(conv_out)
    pool_out = cnn_model.max_pooling(relu_out)
    
    st.success("Features successfully extracted using GPU!")