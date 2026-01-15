import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import mlflow
import mlflow.sklearn
import pickle

np.random.seed(42)
data_size = 100
X = np.random.rand(data_size, 3) * [10, 10, 10]
y = ((X[:, 0] > 3) & (X[:, 1] > 5)).astype(int)

df = pd.DataFrame(X, columns=['years_exp', 'python_score', 'docker_score'])
df['hirable'] = y

mlflow.set_experiment("Candidate_Screening")

with mlflow.start_run():
    X_train, X_test, y_train, y_test = train_test_split(df.drop('hirable',axis=1), df['hirable'], test_size=0.2)

    model = LogisticRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    mlflow.log_metric("accuracy", accuracy)
    mlflow.sklearn.log_model(model, "logistic_regression_model")

    print(f"Model Trained. Accuracy: {accuracy:.2f}")

    with open("screener_model.pkl", "wb") as f:
        pickle.dump(model, f)

    print("Model saved as screener_model.pkl")
