import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def train_model():
    """Train a logistic regression model on the breast cancer dataset."""
    data = load_breast_cancer()
    X = data.data[:, [0, 1, 2, 3]]  # radius, texture, perimeter, area
    y = data.target

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    model = LogisticRegression(max_iter=10000)
    model.fit(X_train, y_train)

    return model, scaler


def predict_cancer(model, scaler, features):
    """Predict cancer from clinical features and return class and probability."""
    X = np.array(features, dtype=float).reshape(1, -1)
    X_scaled = scaler.transform(X)
    prediction = int(model.predict(X_scaled)[0])
    probability = float(model.predict_proba(X_scaled)[0][prediction])
    return prediction, probability
