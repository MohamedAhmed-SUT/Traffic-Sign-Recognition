import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image

st.set_page_config(page_title="Traffic Sign Recognition", layout="centered")

@st.cache_resource
def load_models():
    scratch = tf.keras.models.load_model('models/scratch_model_v2.h5')
    transfer = tf.keras.models.load_model('models/transfer_model_v2.h5')
    return scratch, transfer

scratch_model, transfer_model = load_models()

classes = {
    0: "Speed limit (20km/h)", 1: "Speed limit (30km/h)", 2: "Speed limit (50km/h)", 
    3: "Speed limit (60km/h)", 4: "Speed limit (70km/h)", 5: "Speed limit (80km/h)", 
    6: "End of speed limit (80km/h)", 7: "Speed limit (100km/h)", 8: "Speed limit (120km/h)", 
    9: "No passing", 10: "No passing veh over 3.5 tons", 11: "Right-of-way at intersection", 
    12: "Priority road", 13: "Yield", 14: "Stop", 15: "No vehicles", 
    16: "Veh > 3.5 tons prohibited", 17: "No entry", 18: "General caution", 
    19: "Dangerous curve left", 20: "Dangerous curve right", 21: "Double curve", 
    22: "Bumpy road", 23: "Slippery road", 24: "Road narrows on the right", 
    25: "Road work", 26: "Traffic signals", 27: "Pedestrians", 28: "Children crossing", 
    29: "Bicycles crossing", 30: "Beware of ice/snow", 31: "Wild animals crossing", 
    32: "End speed + passing limits", 33: "Turn right ahead", 34: "Turn left ahead", 
    35: "Ahead only", 36: "Go straight or right", 37: "Go straight or left", 
    38: "Keep right", 39: "Keep left", 40: "Roundabout mandatory", 
    41: "End of no passing", 42: "End no passing veh > 3.5t"
}

st.title("🚦 Traffic Sign Recognition System")
st.write("Upload an image to identify the traffic sign.")

model_choice = st.radio("Choose Model:", ("Scratch CNN", "Transfer Learning"))

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_container_width=True)
    
    target_size = (96, 96) if model_choice == "Transfer Learning" else (32, 32)
   
    img_array = np.array(image)
    img_array = cv2.resize(img_array, target_size)
    img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR) 
    
    if model_choice == "Scratch CNN":
        img_array = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB) 
        img_array = img_array / 255.0
    else:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
        img_array = img_array / 255.0
        
    img_input = np.expand_dims(img_array, axis=0)
    
    
    if model_choice == "Scratch CNN":
        prediction = scratch_model.predict(img_input)
    else:
        prediction = transfer_model.predict(img_input)
        
    class_idx = np.argmax(prediction)
    confidence = np.max(prediction) * 100
    
    st.success(f"**Prediction:** {classes[class_idx]}")
    st.info(f"**Confidence:** {confidence:.2f}%")