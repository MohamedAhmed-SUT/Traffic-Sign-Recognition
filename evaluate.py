import os
import cv2
import cupy as cp
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from preprocessing import preprocess_image
from model_logic import CNNLayerLogic
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

def evaluate_and_plot(test_dir, csv_path, cnn_filters, dense_weights, dense_biases):
    X_test, y_true = [], []
    test_df = pd.read_csv(csv_path)
    
    print(f"Reading {len(test_df)} entries from CSV...")
    
    for index, row in test_df.iterrows():
        img_name = row['Path'].split('/')[-1]
        img_path = os.path.join(test_dir, img_name)
        
        processed_img = preprocess_image(img_path)
        if processed_img is not None:
            X_test.append(processed_img)
            y_true.append(int(row['ClassId']))
            
    if len(X_test) == 0:
        print("No images were loaded. Check your paths!")
        return

    X_test = cp.array(X_test)
    y_true = np.array(y_true)
    y_pred = []
    
    num_filters = cnn_filters.shape[0]
    cnn = CNNLayerLogic(num_filters=num_filters, filter_size=3)
    cnn.filters = cp.array(cnn_filters)
    
    print("Running predictions on test set...")
    for i in range(len(X_test)):
        conv_out = cnn.convolution(X_test[i])
        relu_out = cnn.relu(conv_out)
        pool_out = cnn.max_pooling(relu_out)
        flat_out = pool_out.flatten().reshape(1, -1)
        dense_out = cp.dot(flat_out, cp.array(dense_weights)) + cp.array(dense_biases)
        y_pred.append(int(cp.argmax(dense_out)))
    
    y_pred = np.array(y_pred)
    
    print("-" * 30)
    print(f"Accuracy:  {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred, average='weighted', zero_division=0):.4f}")
    print(f"F1-Score:  {f1_score(y_true, y_pred, average='weighted', zero_division=0):.4f}")
    print("-" * 30)

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(15, 10))
    sns.heatmap(cm, annot=False, cmap='Blues')
    plt.title("Confusion Matrix - Traffic Sign Recognition")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.show()

model = tf.keras.models.load_model('traffic_sign_transfer_model.h5')

test_df = pd.read_csv('data/Test.csv')

test_df['Path'] = test_df['Path'].apply(lambda x: x.split('/')[-1])

test_df['ClassId'] = test_df['ClassId'].astype(str)

test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)


test_generator = test_datagen.flow_from_dataframe(
    dataframe=test_df,
    directory='data/test_images', 
    x_col='Path',
    y_col='ClassId',
    target_size=(96, 96),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)


print("Running predictions...")
y_pred = model.predict(test_generator)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = test_generator.classes


print(classification_report(y_true, y_pred_classes))


cm = confusion_matrix(y_true, y_pred_classes)
plt.figure(figsize=(15, 10))
sns.heatmap(cm, annot=False, cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix - Transfer Learning')
plt.savefig('confusion_matrix_transfer.png')
plt.show()