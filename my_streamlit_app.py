# save_model.py
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
import joblib

print("Creating a dummy model.joblib file...")

# Generate dummy data similar to the description
np.random.seed(42)
num_samples = 500
feature_columns = [f'feature_{i}' for i in range(1, 11)]

# Create features with some variation
X_data = np.random.randn(num_samples, len(feature_columns))
X = pd.DataFrame(X_data, columns=feature_columns)

# Create a target variable that has some correlation with features
# This makes the trained model slightly more meaningful
y = (X['feature_1'] * 0.5 + X['feature_2'] * -0.3 + np.random.randn(num_samples) * 0.5 > 0).astype(int)
y = pd.Series(y, name='target')

# Train a simple Logistic Regression model
model = LogisticRegression(random_state=42, solver='liblinear') # Use liblinear for smaller datasets/binary
model.fit(X, y)

# Save the model
model_file_name = 'model.joblib'
joblib.dump(model, model_file_name)

print(f"Dummy model '{model_file_name}' created successfully.")
print("You can now run the Streamlit app.")