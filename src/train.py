""" 
Analyzes the loaded 
"""

# Import necessary libraries
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from preprocess import load_data

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "outputs").mkdir(exist_ok = True) # Create outputs folder if it doesn't exist
df = load_data() # Load the dataset
X = df[[f"X{i}" for i in range (1, 9)]] # Information used to make predictions
y = df["Y1"] # Heating load: value we want to predict
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42) # Splits the data so that 80% can be used for training and 200% for testing

# Models associates a model name with its ML pipeline
models = {
    "Linear Regression": make_pipeline(
        SimpleImputer(strategy = "median"), 
        LinearRegression()), 
    "Random Forest": make_pipeline(
        SimpleImputer(strategy = "median"), 
        RandomForestRegressor(n_estimators = 200, random_state = 42))
}

results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    rmse = mean_squared_error(y_test, pred) ** 0.5
    r2 = r2_score(y_test, pred)
    results.append({"model": name, "MAE": mae, "RMSE": rmse, "R2": r2})
    print(name, "MAE:", round(mae, 3), "RMSE:", round(rmse, 2), "R2:", round(r2, 3))

    if name == "Random Forest":
        plt.scatter(y_test, pred, alpha = 0.6)
        lo = min(y_test.min(), pred.min())
        hi = max(y_test.max(), pred.max())
        plt.plot([lo, hi], [lo, hi], "k--")
        plt.xlabel("Actual heating load")
        plt.ylabel("Predicted heating load")
        plt.title("Random Forest: actual vs. predicted heating loads")
        plt.tight_layout()
        plt.savefig(ROOT / "outputs" / "predictions.png", dpi = 150)
        plt.close()

pd.DataFrame(results).to_csv(ROOT / "outputs" / "metrics.csv", index = False)
