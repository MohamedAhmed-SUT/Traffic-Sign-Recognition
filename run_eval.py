import pickle
from evaluate import evaluate_and_plot

with open('model_weights.pkl', 'rb') as f:
    data = pickle.load(f)

test_folder = r'data\test_images'
test_csv = r'data\Test.csv'

evaluate_and_plot(test_folder, test_csv, data['cnn_filter'], data['dense_weights'], data['dense_biases'])