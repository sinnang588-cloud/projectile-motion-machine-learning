import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from dataset import generate_dataset
from config import RANDOM_STATE, N_ESTIMATORS


# ============================================================
# 1. SETUP
# ============================================================

BASE = Path(__file__).parent
OUTPUT = BASE / "output"
OUTPUT.mkdir(exist_ok=True)

# Each tuple represents ONE complete projectile trajectory:
# (initial velocity, launch angle, initial height)

HELD_OUT_TRAJECTORIES = [
    (12, 30, 2),
    (20, 45, 6),
    (27, 60, 10)
]


# ============================================================
# 2. GENERATE DATASET
# ============================================================

print("\nGenerating theoretical dataset...")

dataset = generate_dataset()

print(f"Total observations: {len(dataset)}")


# ============================================================
# 3. SEPARATE COMPLETE TRAJECTORIES
# ============================================================

def matches_trajectory(df, trajectory):

    velocity, angle, height = trajectory

    return (
        np.isclose(df["velocity"], velocity) &
        np.isclose(df["angle"], angle) &
        np.isclose(df["height0"], height)
    )


test_masks = [
    matches_trajectory(dataset, trajectory)
    for trajectory in HELD_OUT_TRAJECTORIES
]

test_mask = np.logical_or.reduce(test_masks)

train_data = dataset.loc[~test_mask].copy()
test_data = dataset.loc[test_mask].copy()

print("\nComplete-trajectory split")
print(f"Training observations: {len(train_data)}")
print(f"Testing observations: {len(test_data)}")

# Verify that no held-out launch condition appears in training.

for trajectory in HELD_OUT_TRAJECTORIES:

    assert not matches_trajectory(
        train_data,
        trajectory
    ).any(), f"Trajectory {trajectory} leaked into training."

    assert matches_trajectory(
        test_data,
        trajectory
    ).any(), f"Trajectory {trajectory} is missing from testing."

print("All held-out trajectories are excluded from training.")


# ============================================================
# 4. PREPARE INPUTS AND TARGETS
# ============================================================

FEATURES = [
    "velocity",
    "angle",
    "height0",
    "time"
]

TARGETS = ["x", "y"]

X_train = train_data[FEATURES]
y_train = train_data[TARGETS]

X_test = test_data[FEATURES]
y_test = test_data[TARGETS]


# ============================================================
# 5. DEFINE FOUR REGRESSION MODELS
# ============================================================

models = {

    "Random Forest": RandomForestRegressor(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        random_state=RANDOM_STATE
    ),

    "Gradient Boosting": MultiOutputRegressor(
        GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            random_state=RANDOM_STATE
        )
    )
}


# ============================================================
# 6. TRAIN AND EVALUATE ALL FOUR MODELS
# ============================================================

overall_results = []
trajectory_results = []
prediction_tables = []

for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    predicted_x = predictions[:, 0]
    predicted_y = predictions[:, 1]

    actual_x = y_test["x"].to_numpy()
    actual_y = y_test["y"].to_numpy()

    # Overall metrics across all held-out trajectories.

    for coordinate, actual, predicted in [
        ("Horizontal position", actual_x, predicted_x),
        ("Vertical position", actual_y, predicted_y)
    ]:

        mae = mean_absolute_error(actual, predicted)

        rmse = np.sqrt(
            mean_squared_error(actual, predicted)
        )

        r2 = r2_score(actual, predicted)

        overall_results.append({
            "Model": model_name,
            "Coordinate": coordinate,
            "MAE_m": mae,
            "RMSE_m": rmse,
            "R2": r2
        })

    # Metrics for each complete held-out trajectory.

    for trajectory in HELD_OUT_TRAJECTORIES:

        mask = matches_trajectory(test_data, trajectory).to_numpy()

        trajectory_x_actual = actual_x[mask]
        trajectory_y_actual = actual_y[mask]

        trajectory_x_predicted = predicted_x[mask]
        trajectory_y_predicted = predicted_y[mask]

        for coordinate, actual, predicted in [
            (
                "Horizontal position",
                trajectory_x_actual,
                trajectory_x_predicted
            ),
            (
                "Vertical position",
                trajectory_y_actual,
                trajectory_y_predicted
            )
        ]:

            trajectory_results.append({
                "Model": model_name,
                "Velocity_m_s": trajectory[0],
                "Angle_degrees": trajectory[1],
                "Initial_height_m": trajectory[2],
                "Coordinate": coordinate,
                "MAE_m": mean_absolute_error(actual, predicted),
                "RMSE_m": np.sqrt(
                    mean_squared_error(actual, predicted)
                ),
                "R2": r2_score(actual, predicted)
            })

    # Save individual predictions.

    model_predictions = test_data[
        ["velocity", "angle", "height0", "time", "x", "y"]
    ].copy()

    model_predictions = model_predictions.rename(
        columns={
            "x": "Actual_x",
            "y": "Actual_y"
        }
    )

    model_predictions["Model"] = model_name
    model_predictions["Predicted_x"] = predicted_x
    model_predictions["Predicted_y"] = predicted_y

    prediction_tables.append(model_predictions)

    print(f"{model_name} completed.")


# ============================================================
# 7. SAVE RESULTS
# ============================================================

overall_df = pd.DataFrame(overall_results)

trajectory_df = pd.DataFrame(trajectory_results)

predictions_df = pd.concat(
    prediction_tables,
    ignore_index=True
)

overall_df.to_csv(
    OUTPUT / "complete_trajectory_model_comparison.csv",
    index=False
)

trajectory_df.to_csv(
    OUTPUT / "individual_trajectory_results.csv",
    index=False
)

predictions_df.to_csv(
    OUTPUT / "complete_trajectory_predictions.csv",
    index=False
)


# ============================================================
# 8. DISPLAY RESULTS
# ============================================================

print("\n==========================================")
print("COMPLETE-TRAJECTORY MODEL COMPARISON")
print("==========================================")

print(
    overall_df.to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}"
    )
)

print("\n==========================================")
print("INDIVIDUAL HELD-OUT TRAJECTORY RESULTS")
print("==========================================")

print(
    trajectory_df.to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}"
    )
)

print("\nFiles saved in the output folder:")
print("1. complete_trajectory_model_comparison.csv")
print("2. individual_trajectory_results.csv")
print("3. complete_trajectory_predictions.csv")

print("\nCOMPLETE-TRAJECTORY EVALUATION FINISHED.")
