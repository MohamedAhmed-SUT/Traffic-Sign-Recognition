import os
import cv2
import cupy as cp
import numpy as np
import pickle
from preprocessing import preprocess_image
from model_logic import CNNLayerLogic
from evaluate import evaluate_and_plot

class DenseLayer:
    def __init__(self, input_size, output_size):
        self.weights = cp.random.randn(input_size, output_size) * 0.01
        self.biases = cp.zeros((1, output_size))

    def forward(self, inputs):
        return cp.dot(inputs, self.weights) + self.biases

    def softmax(self, x):
        exp_values = cp.exp(x - cp.max(x, axis=1, keepdims=True))
        return exp_values / cp.sum(exp_values, axis=1, keepdims=True)

def load_dataset(data_dir, max_samples_per_class=500):
    X, y = [], []
    classes = sorted(os.listdir(data_dir))
    for class_id, class_name in enumerate(classes):
        class_path = os.path.join(data_dir, class_name)
        if not os.path.isdir(class_path): continue
        count = 0
        for img_name in os.listdir(class_path):
            if count >= max_samples_per_class: break
            img_path = os.path.join(class_path, img_name)
            processed_img = preprocess_image(img_path)
            if processed_img is not None:
                X.append(processed_img)
                y.append(class_id)
                count += 1
    return cp.array(X), cp.array(y)

def calculate_loss(predictions, targets):
    samples = len(predictions)
    predictions = cp.clip(predictions, 1e-7, 1 - 1e-7)
    correct_confidences = predictions[cp.arange(samples), targets]
    negative_log_likelihoods = -cp.log(correct_confidences)
    return cp.mean(negative_log_likelihoods)

if __name__ == "__main__":
    print("Loading data...")
    X_train, y_train = load_dataset('data/train_images', max_samples_per_class=500)
    
    indices = cp.arange(len(X_train))
    cp.random.shuffle(indices)
    X_train = X_train[indices]
    y_train = y_train[indices]
    
    cnn = CNNLayerLogic(filter_size=3)
    sample_out = cnn.convolution(X_train[0])
    sample_out = cnn.max_pooling(sample_out)
    flattened_size = sample_out.flatten().shape[0]
    
    dense = DenseLayer(input_size=flattened_size, output_size=43)
    
    epochs = 20
    learning_rate = 0.001
    
    print("Starting training...")
    for epoch in range(epochs):
        if epoch > 0 and epoch % 5 == 0:
            learning_rate *= 0.5
            print(f"  >>> Learning Rate updated to: {learning_rate}")
            
        epoch_loss = 0
        correct = 0
        
        for i in range(len(X_train)):
            img = X_train[i]
            target = y_train[i]
            
            if i % 1000 == 0 and i > 0:
                print(f"  --> Processed {i} out of {len(X_train)} images...")
                
            conv_out = cnn.convolution(img)
            relu_out = cnn.relu(conv_out)
            pool_out = cnn.max_pooling(relu_out)
            flat_out = cp.array(cnn.flatten(pool_out)).reshape(1, -1)
            
            dense_out = dense.forward(flat_out)
            probs = dense.softmax(dense_out)
            
            loss = calculate_loss(probs, cp.array([target]))
            epoch_loss += loss
            
            d_out = probs.copy()
            d_out[0, target] -= 1 
            dense.weights -= learning_rate * cp.dot(flat_out.T, d_out)
            dense.biases -= learning_rate * d_out
            
            prediction = cp.argmax(probs, axis=1)
            if prediction == target:
                correct += 1
                
        print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss/len(X_train):.4f} - Accuracy: {correct/len(X_train):.4f}")

    print("Evaluating model...")
    y_pred = []
    for i in range(len(X_train)):
        img = X_train[i]
        conv_out = cnn.convolution(img)
        relu_out = cnn.relu(conv_out)
        pool_out = cnn.max_pooling(relu_out)
        flat_out = cp.array(cnn.flatten(pool_out)).reshape(1, -1)
        dense_out = dense.forward(flat_out)
        probs = dense.softmax(dense_out)
        y_pred.append(cp.argmax(probs, axis=1)[0])
        
    evaluate_and_plot(y_train, cp.array(y_pred))
    
    print("Saving model weights...")
    with open('model_weights.pkl', 'wb') as f:
        pickle.dump({
            'cnn_filter': cnn.filter.get(), 
            'dense_weights': dense.weights.get(), 
            'dense_biases': dense.biases.get()
        }, f)
    print("Done!")