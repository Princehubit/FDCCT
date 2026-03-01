# src/model_training.py
from sklearn.linear_model import LogisticRegression
import joblib

def train_model(X_train, y_train):
    # Train Logistic Regression model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # Save the trained model
    joblib.dump(model, 'model.pkl')
    print("Model trained and saved as model.pkl")
    return model