import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support
from src.preprocessing import load_and_preprocess_data, prepare_final_data

os.makedirs('results', exist_ok=True)

def save_classification_report(report_text, model_name):
    file_path = f'results/report_{model_name.lower().replace(" ", "_")}.txt'
    with open(file_path, 'w') as f:
        f.write(report_text)

def save_confusion_matrix(y_true, y_pred, model_name):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(20, 15))
    sns.heatmap(cm, annot=False, cmap='Blues', fmt='g')
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.savefig(f'results/cm_{model_name.lower().replace(" ", "_")}.png')
    plt.close()

data_dir = 'data/train_images'

models_to_evaluate = {
    "Scratch CNN": "models/scratch_model_v2.h5",
    "Transfer Learning": "models/transfer_model_v2.h5"
}

comparison_results = []

for name, path in models_to_evaluate.items():
    model = tf.keras.models.load_model(path)
    current_size = (96, 96) if name == "Transfer Learning" else (32, 32)
    X, y = load_and_preprocess_data(data_dir, img_size=current_size, augment=False)
    _, _, (X_test, y_test) = prepare_final_data(X, y)
    y_prob = model.predict(X_test)
    y_pred = np.argmax(y_prob, axis=1)
    
    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')
    
    comparison_results.append({
        "Model": name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-Score": f1
    })
    
    save_confusion_matrix(y_test, y_pred, name)
    
    report = classification_report(y_test, y_pred)
    save_classification_report(report, name)

    del X, X_test, model

df_comparison = pd.DataFrame(comparison_results)
df_comparison.to_csv('results/model_comparison.csv', index=False)

plt.figure(figsize=(10, 6))
df_comparison.set_index('Model')['Accuracy'].plot(kind='bar', color=['skyblue', 'salmon'])
plt.title('Model Accuracy Comparison')
plt.ylabel('Accuracy Score')
plt.ylim(0, 1)
plt.savefig('results/accuracy_comparison_chart.png')
plt.close()