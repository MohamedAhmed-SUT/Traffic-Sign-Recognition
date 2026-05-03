import streamlit as st
import cupy as cp
import cv2
import numpy as np
import pickle
from preprocessing import preprocess_image
from model_logic import CNNLayerLogic

st.set_page_config(page_title="Traffic Sign Recognition", page_icon="🚦")

class DenseLayer:
    def __init__(self, input_size, output_size):
        self.weights = None
        self.biases = None

    def load_weights(self, weights, biases):
        self.weights = cp.array(weights)
        self.biases = cp.array(biases)

    def forward(self, inputs):
        return cp.dot(inputs, self.weights) + self.biases

    def softmax(self, x):
        exp_values = cp.exp(x - cp.max(x, axis=1, keepdims=True))
        return exp_values / cp.sum(exp_values, axis=1, keepdims=True)

@st.cache_resource
def load_model_and_weights():
    with open('model_weights.pkl', 'rb') as f:
        data = pickle.load(f)
    
    cnn = CNNLayerLogic(filter_size=3)
    cnn.filter = cp.array(data['cnn_filter'])
    
    flattened_size = data['dense_weights'].shape[0]
    dense = DenseLayer(input_size=flattened_size, output_size=43)
    dense.load_weights(data['dense_weights'], data['dense_biases'])
    
    return cnn, dense

def get_class_name(class_id):
    classes = {
        0: "Speed limit (20km/h)", 1: "Speed limit (30km/h)", 2: "Speed limit (50km/h)",
        3: "Speed limit (60km/h)", 4: "Speed limit (70km/h)", 5: "Speed limit (80km/h)",
        6: "End of speed limit (80km/h)", 7: "Speed limit (100km/h)", 8: "Speed limit (120km/h)",
        9: "No passing", 10: "No passing for vehicles over 3.5 metric tons",
        11: "Right-of-way at the next junction", 12: "Priority road", 13: "Yield",
        14: "Stop", 15: "No vehicles", 16: "Vehicles over 3.5 metric tons prohibited",
        17: "No entry", 18: "General caution", 19: "Dangerous curve to the left",
        20: "Dangerous curve to the right", 21: "Double curve", 22: "Bumpy road",
        23: "Slippery road", 24: "Road narrows on the right", 25: "Road work",
        26: "Traffic signals", 27: "Pedestrians", 28: "Children crossing",
        29: "Bicycles crossing", 30: "Beware of ice/snow", 31: "Wild animals crossing",
        32: "End of all speed and passing limits", 33: "Turn right ahead",
        34: "Turn left ahead", 35: "Ahead only", 36: "Go straight or right",
        37: "Go straight or left", 38: "Keep right", 39: "Keep left",
        40: "Roundabout mandatory", 41: "End of no passing",
        42: "End of no passing by vehicles over 3.5 metric tons"
    }
    return classes.get(class_id, "Unknown")

st.title("🚦 Traffic Sign Recognition")
st.write("Real-time inference using custom CNN logic and GPU acceleration.")

try:
    cnn_model, dense_model = load_model_and_weights()
    st.sidebar.success("Model weights loaded successfully!")
except FileNotFoundError:
    st.sidebar.error("Weights file not found. Please train the model first.")
    st.stop()

uploaded_file = st.file_uploader("Choose a traffic sign image...", type=["jpg", "png", "ppm"])

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    
    col1, col2 = st.columns(2)
    with col1:
        st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption='Uploaded Image', use_column_width=True)
    
    with col2:
        st.write("🔍 **Processing...**")
        
        processed_img = preprocess_image(img)
        if processed_img is not None:
            gpu_img = cp.array(processed_img)
            
            conv_out = cnn_model.convolution(gpu_img)
            relu_out = cnn_model.relu(conv_out)
            pool_out = cnn_model.max_pooling(relu_out)
            flat_out = cp.array(cnn_model.flatten(pool_out)).reshape(1, -1)
            
            dense_out = dense_model.forward(flat_out)
            probs = dense_model.softmax(dense_out)
            
            max_prob = cp.max(probs).item()
            prediction = cp.argmax(probs, axis=1).item()
            
            st.write(f"**Confidence Score:** {max_prob:.2%}")
            
            if max_prob < 0.60:
                st.warning("⚠️ Result: **Unknown / Not Sure**")
                st.info("The model is not confident enough to classify this sign.")
            else:
                result_name = get_class_name(prediction)
                st.success(f"✅ Prediction: **{result_name}**")
        else:
            st.error("Error in image preprocessing.")