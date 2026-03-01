import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

# Load trained model
model = joblib.load('model.pkl')

st.title("💳 Credit Card Fraud Detection")

# Option 1: Upload CSV to evaluate
uploaded_file = st.file_uploader("Upload CSV file for batch prediction", type="csv")
if uploaded_file:
    data = pd.read_csv(uploaded_file)
    X = data.drop('Class', axis=1)
    y = data['Class']
    
    # Make predictions
    y_pred = model.predict(X)
    
    st.subheader("✅ Predictions")
    data['Prediction'] = y_pred
    st.dataframe(data.head(10))
    
    # Show metrics
    st.subheader("📊 Evaluation Metrics")
    st.write("Confusion Matrix:")
    cm = confusion_matrix(y, y_pred)
    st.write(cm)
    
    st.write("Classification Report:")
    report = classification_report(y, y_pred, output_dict=True)
    st.json(report)
    
    # Confusion matrix plot
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    st.pyplot(fig)

# Option 2: Single transaction prediction
st.subheader("Or Predict a Single Transaction")
st.write("Enter transaction features:")

# Assuming your dataset has V1-V28 + Amount
features = []
for i in range(1, 29):
    features.append(st.number_input(f"V{i}", value=0.0))

amount = st.number_input("Amount", value=0.0)
features.append(amount)

if st.button("Predict"):
    input_data = np.array(features).reshape(1, -1)
    prediction = model.predict(input_data)
    
    if prediction[0] == 0:
        st.success("✅ The transaction is Genuine.")
    else:
        st.error("🚨 The transaction is FRAUDULENT!")