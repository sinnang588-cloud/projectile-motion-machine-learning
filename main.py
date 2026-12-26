# main.py

from dataset import generate_dataset
from model import train_model
from evaluation import evaluate
from plots import prediction_plot

print("\nGenerating theoretical dataset...")

df = generate_dataset()

print("Training Random Forest...")

model, X_test, y_test, pred = train_model(df)

mae, rmse, r2 = evaluate(y_test, pred)

print("\nResults")
print(f"MAE : {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R²  : {r2:.4f}")

prediction_plot(y_test, pred)

print("\nGraphs saved to output/")