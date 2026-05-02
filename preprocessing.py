import cv2
import numpy as np

def preprocess_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    img = cv2.resize(img, (32, 32))
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    equ = cv2.equalizeHist(gray)
    
    normalized_img = equ / 255.0
    
    return normalized_img