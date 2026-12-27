import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from dataset import generate_dataset
from physics import projectile_position
from sklearn.ensemble import RandomForestRegressor
from config import N_ESTIMATORS, RANDOM_STATE

BASE = Path(__file__).parent
OUTPUT = BASE / "output"
OUTPUT.mkdir(exist_ok=True)


# ============================================================
# 1. Load PhET validation data
# ============================================================

phet = pd.read_csv(
    BASE / "phet_data" / "validation_data.csv"
)

required_columns = {"time", "range", "height"}

if not required_columns.issubset(phet.columns):
    raise ValueError(
        "PhET CSV must contain: time, range, height"
    )

phet = phet.sort_values("time").reset_index(drop=True)

assert len(phet) == 22, (
    f"Expected 22 measurements, found {len(phet)}"
)

assert np.isclose(phet["time"].iloc[0], 0.0)
assert np.isclose(phet["range"].iloc[0], 0.0)
assert np.isclose(phet["height"].iloc[0], 10.0)

assert phet["time"].between(0, 5).all(), (
    "PhET measurement times must be within 0–5 seconds."
)

assert phet["time"].is_monotonic_increasing, (
    "PhET times must be in chronological order."
)

print("\nPhET validation data loaded.")
print(f"Measurements: {len(phet)}")
print("Initial PhET conditions verified.")

# ============================================================
# 2. Generate theoretical training dataset
# ============================================================

dataset = generate_dataset()

# Remove the exact PhET launch condition from training.
# This makes the PhET trajectory an unseen validation case.

dataset = dataset[
    ~(
        (dataset["velocity"] == 15) &
        (dataset["angle"] == 45) &
        (dataset["height0"] == 10)
    )
].reset_index(drop=True)

print("Training dataset prepared.")
print(f"Training rows: {len(dataset)}")


# ============================================================
# 3. Train Random Forest
# ============================================================
print("\nTraining Random Forest...")

X_train = dataset[
    ["velocity", "angle", "height0", "time"]
]

y_train = dataset[["x", "y"]]

model = RandomForestRegressor(
    n_estimators=N_ESTIMATORS,
    random_state=RANDOM_STATE
)

model.fit(X_train, y_train)

print("Model training complete.")
print(f"Training rows used: {len(X_train)}")


# ============================================================
# 4. Calculate theoretical trajectory
# ============================================================

x_theory = []
y_theory = []

for t in phet["time"]:
    x, y = projectile_position(
        15,
        45,
        10,
        t
    )

    x_theory.append(x)
    y_theory.append(y)

x_theory = np.array(x_theory)
y_theory = np.array(y_theory)


# ============================================================
# 5. Predict the same trajectory using ML
# ============================================================

inputs = pd.DataFrame({
    "velocity": np.full(len(phet), 15.0),
    "angle": np.full(len(phet), 45.0),
    "height0": np.full(len(phet), 10.0),
    "time": phet["time"]
})

assert np.all(inputs["velocity"] == 15.0)
assert np.all(inputs["angle"] == 45.0)
assert np.all(inputs["height0"] == 10.0)

prediction = model.predict(inputs)

x_ml = prediction[:, 0]
y_ml = prediction[:, 1]

prediction_table = pd.DataFrame({
    "Time (s)": phet["time"],
    "PhET X (m)": phet["range"],
    "ML X (m)": x_ml,
    "PhET Y (m)": phet["height"],
    "ML Y (m)": y_ml
})

prediction_table.to_csv(
    OUTPUT / "corrected_phet_predictions.csv",
    index=False
)

print("\nCorrected prediction table:")
print(prediction_table.to_string(index=False))


# ============================================================
# 6. Calculate validation metrics
# ============================================================

def calculate_metrics(true, predicted):
    mae = mean_absolute_error(true, predicted)
    rmse = np.sqrt(mean_squared_error(true, predicted))
    r2 = r2_score(true, predicted)

    return mae, rmse, r2


results = []

# Theory vs PhET
mae, rmse, r2 = calculate_metrics(
    phet["range"],
    x_theory
)

results.append([
    "Theory vs PhET",
    "Horizontal position",
    mae,
    rmse,
    r2
])

mae, rmse, r2 = calculate_metrics(
    phet["height"],
    y_theory
)

results.append([
    "Theory vs PhET",
    "Vertical position",
    mae,
    rmse,
    r2
])


# ML vs PhET
mae, rmse, r2 = calculate_metrics(
    phet["range"],
    x_ml
)

results.append([
    "ML vs PhET",
    "Horizontal position",
    mae,
    rmse,
    r2
])

mae, rmse, r2 = calculate_metrics(
    phet["height"],
    y_ml
)

results.append([
    "ML vs PhET",
    "Vertical position",
    mae,
    rmse,
    r2
])


# ML vs Theory
mae, rmse, r2 = calculate_metrics(
    x_theory,
    x_ml
)

results.append([
    "ML vs Theory",
    "Horizontal position",
    mae,
    rmse,
    r2
])

mae, rmse, r2 = calculate_metrics(
    y_theory,
    y_ml
)

results.append([
    "ML vs Theory",
    "Vertical position",
    mae,
    rmse,
    r2
])


metrics = pd.DataFrame(
    results,
    columns=[
        "Comparison",
        "Coordinate",
        "MAE_m",
        "RMSE_m",
        "R2"
    ]
)


# ============================================================
# 7. Save metrics
# ============================================================

metrics_file = OUTPUT / "validation_metrics.csv"

metrics.to_csv(
    metrics_file,
    index=False
)

print("\n==============================")
print("VALIDATION RESULTS")
print("==============================")

print(
    metrics.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print(f"\nMetrics saved to:")
print(metrics_file)


# ============================================================
# 8. Final three-way trajectory graph
# ============================================================

plt.figure(figsize=(9, 6))

plt.plot(
    x_theory,
    y_theory,
    linewidth=2,
    label="Theoretical Kinematics"
)

plt.plot(
    x_ml,
    y_ml,
    "--",
    linewidth=2,
    label="Random Forest Prediction"
)

plt.scatter(
    phet["range"],
    phet["height"],
    s=30,
    label="PhET Measurements"
)

plt.xlabel("Horizontal Range (m)")
plt.ylabel("Vertical Height (m)")

plt.title(
    "Comparison of Theoretical, Machine Learning and PhET Trajectories"
)

plt.grid(True)
plt.legend()

figure_file = OUTPUT / "final_three_way_comparison.png"

plt.savefig(
    figure_file,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nFinal comparison figure saved to:")
print(figure_file)

print("\nDONE.")
