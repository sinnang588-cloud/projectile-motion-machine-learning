# plots.py

import matplotlib.pyplot as plt
from pathlib import Path

OUTPUT = Path("output")
OUTPUT.mkdir(exist_ok=True)

def prediction_plot(y_true, y_pred):

    plt.figure(figsize=(6,6))

    plt.scatter(
        y_true["x"],
        y_pred[:,0],
        alpha=0.4
    )

    plt.xlabel("True x")
    plt.ylabel("Predicted x")
    plt.grid()

    plt.savefig(OUTPUT/"prediction_x.png", dpi=300)
    plt.close()

    plt.figure(figsize=(6,6))

    plt.scatter(
        y_true["y"],
        y_pred[:,1],
        alpha=0.4
    )

    plt.xlabel("True y")
    plt.ylabel("Predicted y")
    plt.grid()

    plt.savefig(OUTPUT/"prediction_y.png", dpi=300)
    plt.close()