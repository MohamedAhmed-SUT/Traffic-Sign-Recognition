# Traffic Sign Recognition System (Professional Version)

## 📌 Project Description
This project implements a complete Deep Learning pipeline for identifying 43 different classes of traffic signs using the **GTSRB (German Traffic Sign Recognition Benchmark)** dataset. The project compares two distinct approaches: a **Custom CNN built from scratch** and a **Transfer Learning** model using MobileNetV2.

## 🚀 Key Features
- **Modular Architecture:** Organized folder structure separating source code, data, models, and results.
- **Advanced Preprocessing:** Real-time image resizing (32x32) and RGB normalization.
- **Manual Data Augmentation:** Custom implementation of rotation and zoom to improve model generalization.
- **High-Performance Scratch CNN:** A manually designed architecture that achieved **99.86% accuracy**.
- **Two-Phase Transfer Learning:** MobileNetV2 implementation with a specialized freezing/fine-tuning strategy.
- **Live Deployment:** Interactive Web Application built with **Streamlit** for real-time sign classification.

## 📁 Project Structure
```text
new_version/
├── src/                    # Source Code (Logic)
│   ├── preprocessing.py    # Data loading and augmentation logic
│   ├── model.py            # Scratch CNN architecture definition
│   └── transfer_model.py   # MobileNetV2 pipeline & fine-tuning logic
├── data/                   # Dataset directory
│   └── train_images/       # Classified traffic sign images (0-42)
├── models/                 # Saved trained models (.h5 format)
├── results/                # Generated evaluation reports and plots
├── train_new.py            # Main script to train both models
├── evaluate_new.py         # Script for testing and performance metrics
├── app.py                  # Streamlit Web Deployment script
└── requirements.txt        # List of required Python libraries