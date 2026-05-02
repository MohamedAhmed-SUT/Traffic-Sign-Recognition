# Traffic-Sign-Recognition (Custom CNN from Scratch)
Image Processing &amp; Computer Vision Project (2025-2-Eng) - Team 12. Traffic Sign Recognition using classical CV techniques on the GTSRB dataset.

## 1. Project Overview
This project implements a complete end-to-end Computer Vision pipeline for classifying German Traffic Signs (GTSRB). Per project guidelines, a Custom Convolutional Neural Network (CNN) was built entirely from scratch utilizing `CuPy` for GPU acceleration, avoiding high-level deep learning frameworks like PyTorch or Keras.

## 2. Dataset
*   **Source:** GTSRB (German Traffic Sign Recognition Benchmark)
*   **Classes:** 43 different traffic sign categories.
*   **Condition:** Raw images heavily varying in illumination and size.

## 3. Preprocessing Pipeline
1.  **Resize:** All images are resized to `32x32` pixels to ensure uniform input dimensions.
2.  **Grayscale Conversion:** Reduces computational complexity by converting 3-channel RGB to 1-channel.
3.  **Histogram Equalization:** Enhances contrast to mitigate the severe lighting variations in the raw dataset.
4.  **Normalization:** Pixel values are scaled to a `[0, 1]` range for numerical stability during matrix operations.

## 4. Model Architecture (Built from Scratch)
*   **Convolutional Layer:** Extracts spatial features using a custom 3x3 filter.
*   **ReLU Activation:** Introduces non-linearity.
*   **Max Pooling:** Downsamples the feature map using a 2x2 window with a stride of 2.
*   **Flatten:** Reshapes the 2D feature map into a 1D vector.
*   **Dense (Fully Connected) Layer:** Computes logits for the 43 classes.
*   **Softmax:** Converts logits into class probabilities.

## 5. Evaluation & Results
The model is evaluated using standard classification metrics (Accuracy, Precision, Recall, F1-Score). A Confusion Matrix is generated via `seaborn` to visualize per-class performance.

## 6. Deployment
A web application is provided using **Streamlit**. It allows users to upload raw traffic sign images and performs real-time preprocessing and inference using the custom trained CNN weights.

### How to Run
```bash
pip install -r requirements.txt
python main.py
streamlit run app.py