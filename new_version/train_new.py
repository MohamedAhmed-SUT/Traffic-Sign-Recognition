import os
import tensorflow as tf
from src.preprocessing import load_and_preprocess_data, prepare_final_data
from src.model import build_cnn_model
from src.transfer_model import build_transfer_model, apply_fine_tuning

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print("GPU is available and will be used.")
else:
    print("GPU not found, using CPU.")

data_dir = 'data/train_images'
X, y = load_and_preprocess_data(data_dir, img_size=(32, 32), augment=True)
(X_train, y_train), (X_val, y_val), (X_test, y_test) = prepare_final_data(X, y)

print("Starting Scratch CNN Training...")
model_scratch = build_cnn_model(input_shape=(32, 32, 3), num_classes=43)
model_scratch.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=20, batch_size=32)
model_scratch.save('models/scratch_model_v2.h5')

print("Loading NEW data for Transfer Learning (224x224)...")
X_tl, y_tl = load_and_preprocess_data(data_dir, img_size=(96, 96), augment=False)
(X_train_tl, y_train_tl), (X_val_tl, y_val_tl), _ = prepare_final_data(X_tl, y_tl)

print("Starting Transfer Learning Training (Phase 1)...")
model_transfer, base_model = build_transfer_model(input_shape=(96, 96, 3), num_classes=43)
model_transfer.fit(X_train_tl, y_train_tl, validation_data=(X_val_tl, y_val_tl), epochs=5, batch_size=32)

print("Starting Transfer Learning Training (Phase 2 - Fine Tuning)...")
model_transfer = apply_fine_tuning(model_transfer, base_model)
model_transfer.fit(X_train_tl, y_train_tl, validation_data=(X_val_tl, y_val_tl), epochs=5, batch_size=32)
model_transfer.save('models/transfer_model_v2.h5')