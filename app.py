import streamlit as st
import cupy as cp
import cv2
import numpy as np
import pickle
from preprocessing import preprocess_image
from model_logic import CNNLayerLogic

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
    num_filters = data['cnn_filter'].shape[0]
    cnn = CNNLayerLogic(num_filters=num_filters, filter_size=3)
    cnn.filters = cp.array(data['cnn_filter'])
    dense = DenseLayer(input_size=data['dense_weights'].shape[0], output_size=43)
    dense.load_weights(data['dense_weights'], data['dense_biases'])
    return cnn, dense

def get_class_name(class_id):
    classes = {0: "Speed limit (20km/h)", 1: "Speed limit (30km/h)", 2: "Speed limit (50km/h)", 3: "Speed limit (60km/h)", 4: "Speed limit (70km/h)", 5: "Speed limit (80km/h)", 6: "End of speed limit (80km/h)", 7: "Speed limit (100km/h)", 8: "Speed limit (120km/h)", 9: "No passing", 10: "No passing for vehicles over 3.5 metric tons", 11: "Right-of-way at the next junction", 12: "Priority road", 13: "Yield", 14: "Stop", 15: "No vehicles", 16: "Vehicles over 3.5 metric tons prohibited", 17: "No entry", 18: "General caution", 19: "Dangerous curve to the left", 20: "Dangerous curve to the right", 21: "Double curve", 22: "Bumpy road", 23: "Slippery road", 24: "Road narrows on the right", 25: "Road work", 26: "Traffic signals", 27: "Pedestrians", 28: "Children crossing", 29: "Bicycles crossing", 30: "Beware of ice/snow", 31: "Wild animals crossing", 32: "End of all speed and passing limits", 33: "Turn right ahead", 34: "Turn left ahead", 35: "Ahead only", 36: "Go straight or right", 37: "Go straight or left", 38: "Keep right", 39: "Keep left", 40: "Roundabout mandatory", 41: "End of no passing", 42: "End of no passing by vehicles over 3.5 metric tons"}
    return classes.get(class_id, "Unknown")

st.title("🚦 Traffic Sign Recognition")
cnn_model, dense_model = load_model_and_weights()
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "ppm"])
if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), width=200)
    processed_img = preprocess_image(img)
    if processed_img is not None:
        gpu_img = cp.array(processed_img)
        conv_out = cnn_model.convolution(gpu_img)
        relu_out = cnn_model.relu(conv_out)
        pool_out = cnn_model.max_pooling(relu_out)
        flat_out = pool_out.flatten().reshape(1, -1)
        dense_out = dense_model.forward(flat_out)
        probs = dense_model.softmax(dense_out)
        prediction = cp.argmax(probs).item()
        st.success(f"Prediction: {get_class_name(prediction)}")