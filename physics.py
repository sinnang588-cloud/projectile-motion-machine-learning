# physics.py

import numpy as np
from config import GRAVITY

def projectile_position(v0, angle_deg, y0, t):
    theta = np.radians(angle_deg)

    x = v0 * np.cos(theta) * t
    y = y0 + v0 * np.sin(theta) * t - 0.5 * GRAVITY * t**2

    return x, y