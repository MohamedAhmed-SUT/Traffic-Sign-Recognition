import os
import cv2
import cupy as cp
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from preprocessing import preprocess_image
from model_logic import CNNLayerLogic
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

def evaluate_scratch_model(test_dir, csv_path, weights_path):
    with open(weights_path, 'rb') as f:
        data = pickle.load(f)
    
    test_df = pd.read_csv(csv_path)
    X_test, y_true = [], []
    
    print(f"Loading data for Scratch Model evaluation...")
    for _, row in test_df.iterrows():
        img_name = row['Path'].split('/')[-1]
        img_path = os.path.join(test_dir, img_name)
        processed = preprocess_image(img_path)
        if processed is not None:
            X_test.append(processed)
            y_true.append(int(row['ClassId']))

    X_test = cp.array(X_test)
    y_true = np.array(y_true)
    
    cnn = CNNLayerLogic(num_filters=data['cnn_filter'].shape[0])
    cnn.filters = cp.array(data['cnn_filter'])
    dense_w = cp.array(data['dense_weights'])
    dense_b = cp.array(data['dense_biases'])

    y_pred = []
    print("Running Scratch Model predictions...")
    for i in range(len(X_test)):
        conv = cnn.convolution(X_test[i])
        relu = cnn.relu(conv)
        pool = cnn.max_pooling(relu)
        flat = pool.flatten().reshape(1, -1)
        out = cp.dot(flat, dense_w) + dense_b
        y_pred.append(int(cp.argmax(out)))

    y_pred = np.array(y_pred)
    
    print("\n" + "="*30)
    print("SCRATCH CNN MODEL REPORT")
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print("="*30)
    print(classification_report(y_true, y_pred))
    
    return y_true, y_pred

if __name__ == "__main__":
    test_folder = 'data/test_images'
    test_csv = 'data/Test.csv'
    weights_file = 'model_weights.pkl'
    
    y_true_scratch, y_pred_scratch = evaluate_scratch_model(test_folder, test_csv, weights_file)

    print("\nLoading Transfer Learning Model...")
    model_tl = tf.keras.models.load_model('traffic_sign_transfer_model.h5')
    
    test_df_tl = pd.read_csv(test_csv)
    test_df_tl['Path'] = test_df_tl['Path'].apply(lambda x: x.split('/')[-1])
    test_df_tl['ClassId'] = test_df_tl['ClassId'].astype(str)

    test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
    test_generator = test_datagen.flow_from_dataframe(
        dataframe=test_df_tl,
        directory=test_folder, 
        x_col='Path',
        y_col='ClassId',
        target_size=(96, 96),
        batch_size=32,
        class_mode='categorical',
        shuffle=False
    )

    print("Running Transfer Learning Model predictions...")
    y_pred_tl_prob = model_tl.predict(test_generator)
    y_pred_tl = np.argmax(y_pred_tl_prob, axis=1)
    y_true_tl = test_generator.classes

    print("\n" + "="*30)
    print("TRANSFER LEARNING MODEL REPORT")
    print(f"Accuracy: {accuracy_score(y_true_tl, y_pred_tl):.4f}")
    print("="*30)
    print(classification_report(y_true_tl, y_pred_tl))

    cm = confusion_matrix(y_true_scratch, y_pred_scratch)
    plt.figure(figsize=(15, 10))
    sns.heatmap(cm, annot=False, cmap='Blues')
    plt.title("Confusion Matrix - Scratch CNN (Final Evaluation)")
    plt.ylabel("Actual Label")
    plt.xlabel("Predicted Label")
    plt.show()