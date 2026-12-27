
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from dataset import generate_dataset


# ============================================================
# 1. PROJECT AND OUTPUT DIRECTORIES
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = ["velocity", "angle", "height0", "time"]
TARGETS = ["x", "y"]

HELD_OUT_TRAJECTORIES = [
    (12, 30, 2),
    (20, 45, 6),
    (27, 60, 10),
]


# ============================================================
# 2. GENERATE DATASET
# ============================================================

print("\nGenerating theoretical dataset...")

data = generate_dataset()

print(f"Total observations: {len(data)}")


# ============================================================
# 3. COMPLETE-TRAJECTORY SPLIT
# ============================================================

def matches_trajectory(frame, trajectory):
    velocity, angle, height = trajectory

    return (
        np.isclose(frame["velocity"], velocity)
        & np.isclose(frame["angle"], angle)
        & np.isclose(frame["height0"], height)
    )


test_masks = [
    np.asarray(matches_trajectory(data, trajectory), dtype=bool)
    for trajectory in HELD_OUT_TRAJECTORIES
]

test_mask = np.logical_or.reduce(test_masks)

train_data = data.loc[~test_mask].copy()
test_data = data.loc[test_mask].copy()

print("\nComplete-trajectory split")
print(f"Training observations: {len(train_data)}")
print(f"Testing observations: {len(test_data)}")

for trajectory in HELD_OUT_TRAJECTORIES:
    assert not matches_trajectory(train_data, trajectory).any()

print("All held-out trajectories are excluded from training.")


# ============================================================
# 4. PREPARE DATA
# ============================================================

X_train = train_data[FEATURES]
y_train = train_data[TARGETS]

X_test = test_data[FEATURES]
y_test = test_data[TARGETS]


# ============================================================
# 5. DEFINE MODELS
# ============================================================

models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": MultiOutputRegressor(
        GradientBoostingRegressor(
            n_estimators=100,
            random_state=42
        )
    ),
}


# ============================================================
# 6. TRAIN AND EVALUATE
# ============================================================

overall_results = []
trajectory_results = []
prediction_frames = []

print("\nStarting model comparison...")

for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    for index, target in enumerate(TARGETS):

        actual = y_test[target].to_numpy()
        predicted = predictions[:, index]

        overall_results.append({
            "Model": model_name,
            "Coordinate": target,
            "MAE": mean_absolute_error(actual, predicted),
            "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
            "R2": r2_score(actual, predicted)
        })

    model_predictions = test_data.copy()

    model_predictions["predicted_x"] = predictions[:, 0]
    model_predictions["predicted_y"] = predictions[:, 1]
    model_predictions["model"] = model_name

    prediction_frames.append(model_predictions)

    for trajectory in HELD_OUT_TRAJECTORIES:

        mask = np.asarray(
            matches_trajectory(test_data, trajectory),
            dtype=bool
        )

        trajectory_test = test_data.loc[mask]
        actual_values = trajectory_test[TARGETS].to_numpy()
        predicted_values = predictions[mask]

        for index, target in enumerate(TARGETS):

            actual = actual_values[:, index]
            predicted = predicted_values[:, index]

            trajectory_results.append({
                "Model": model_name,
                "Velocity": trajectory[0],
                "Angle": trajectory[1],
                "Initial Height": trajectory[2],
                "Coordinate": target,
                "MAE": mean_absolute_error(actual, predicted),
                "RMSE": np.sqrt(
                    mean_squared_error(actual, predicted)
                ),
                "R2": r2_score(actual, predicted)
            })


# ============================================================
# 7. SAVE CSV RESULTS
# ============================================================

overall_df = pd.DataFrame(overall_results)
trajectory_df = pd.DataFrame(trajectory_results)
predictions_df = pd.concat(prediction_frames, ignore_index=True)

overall_df.to_csv(
    OUTPUT_DIR / "complete_trajectory_model_comparison.csv",
    index=False
)

trajectory_df.to_csv(
    OUTPUT_DIR / "individual_trajectory_results.csv",
    index=False
)

predictions_df.to_csv(
    OUTPUT_DIR / "complete_trajectory_predictions.csv",
    index=False
)


# ============================================================
# 8. DISPLAY RESULTS
# ============================================================

print("\nOVERALL MODEL COMPARISON")
print(overall_df.to_string(index=False))

print("\nINDIVIDUAL TRAJECTORY RESULTS")
print(trajectory_df.to_string(index=False))


# ============================================================
# 9. SAVE RMSE GRAPHS
# ============================================================

for target in TARGETS:

    target_results = overall_df[
        overall_df["Coordinate"] == target
    ]

    plt.figure(figsize=(10, 6))

    plt.bar(
        target_results["Model"],
        target_results["RMSE"]
    )

    plt.title(f"Model Comparison: {target.upper()} RMSE")
    plt.xlabel("Regression Model")
    plt.ylabel("RMSE (m)")
    plt.xticks(rotation=20)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"model_comparison_{target}_rmse.png",
        dpi=300
    )

    plt.close()


print("\nVALIDATION COMPLETED SUCCESSFULLY")
print(f"All results saved in: {OUTPUT_DIR}")
