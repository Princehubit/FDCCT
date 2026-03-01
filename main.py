import warnings
import numpy as np

# Suppress all non-fatal Python warnings
warnings.filterwarnings("ignore") 

# Specifically suppress the M4-related NumPy math warnings
np.seterr(divide='ignore', over='ignore', invalid='ignore')


# main.py
from src.data_preprocessing import load_and_preprocess_data
from src.model_training import train_model
from src.model_evaluation import evaluate_model

if __name__ == "__main__":
    # Load and preprocess data
    X_train, X_test, y_train, y_test = load_and_preprocess_data('data/creditcard.csv')

    # Train the model
    model = train_model(X_train, y_train)

    # Evaluate the model
    evaluate_model(model, X_test, y_test)