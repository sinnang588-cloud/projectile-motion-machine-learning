# config.py

import numpy as np

# Physics constant
GRAVITY = 9.81

# Dataset ranges
VELOCITIES = np.arange(5, 31, 1)      # 5–30 m/s
ANGLES = np.arange(15, 76, 5)         # 15–75°
HEIGHTS = np.arange(0, 11, 2)         # 0–10 m
TIMES = np.arange(0, 5.01, 0.1)

# Random Forest
TEST_SIZE = 0.2
RANDOM_STATE = 42
N_ESTIMATORS = 200