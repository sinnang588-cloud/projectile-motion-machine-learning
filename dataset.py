# dataset.py

import pandas as pd

from config import VELOCITIES, ANGLES, HEIGHTS, TIMES
from physics import projectile_position

def generate_dataset():

    rows = []

    for v in VELOCITIES:
        for angle in ANGLES:
            for h in HEIGHTS:
                for t in TIMES:

                    x, y = projectile_position(v, angle, h, t)

                    if y >= 0:

                        rows.append([v, angle, h, t, x, y])

    df = pd.DataFrame(
        rows,
        columns=["velocity","angle","height0","time","x","y"]
    )

    return df