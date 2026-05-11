import os
import cv2
import numpy as np
import random
from sklearn.model_selection import train_test_split

def rotate_image(img):
    angle = random.uniform(-15, 15)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1)
    return cv2.warpAffine(img, M, (w, h))

def zoom_image(img):
    zoom_factor = random.uniform(1.1, 1.3)
    h, w = img.shape[:2]
    new_h, new_w = int(h * zoom_factor), int(w * zoom_factor)
    img_zoomed = cv2.resize(img, (new_w, new_h))
    start_h = (new_h - h) // 2
    start_w = (new_w - w) // 2
    return img_zoomed[start_h:start_h+h, start_w:start_w+w]

def load_and_preprocess_data(data_dir, img_size=(32, 32), augment=True):
    images = []
    labels = []
    classes = os.listdir(data_dir)

    for class_id in classes:
        class_path = os.path.join(data_dir, class_id)
        if not os.path.isdir(class_path):
            continue
            
        for img_name in os.listdir(class_path):
            img_path = os.path.join(class_path, img_name)
            img = cv2.imread(img_path)
            if img is None: continue
            
            img = cv2.resize(img, img_size)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            normalized_img = (img / 255.0).astype('float32')
            
            images.append(normalized_img)
            labels.append(int(class_id))
            
            if augment:
                images.append(rotate_image(normalized_img))
                labels.append(int(class_id))
                images.append(zoom_image(normalized_img))
                labels.append(int(class_id))

    X = np.array(images)
    y = np.array(labels)
    
    return X, y

def prepare_final_data(X, y):
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)