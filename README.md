# projectile-motion-machine-learning
Python source code for a computational physics investigation of machine-learning-based projectile trajectory prediction.

# Projectile Motion Prediction Using Machine Learning

## Research Overview

This repository contains the Python source code developed for the research investigation into predicting projectile trajectories using machine-learning regression models.

The project investigates the relationship between initial velocity, launch angle, initial height, and elapsed time in predicting horizontal and vertical projectile positions.

## Computational Modules

- `main.py`: Main execution script.
- `config.py`: Stores computational parameters and constants.
- `physics.py`: Implements theoretical projectile-motion equations.
- `dataset.py`: Generates and processes the theoretical dataset.
- `model.py`: Trains the Random Forest regression model.
- `evaluation.py`: Calculates prediction performance metrics.
- `validation.py`: Performs trajectory validation.
- `phet_validation.py`: Conducts the PhET simulation comparison.
- `plots.py`: Generates prediction and evaluation graphs.

## Software Requirements

Python 3 and the following libraries:

- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## Execution

Run the main program from the project directory to generate the theoretical dataset, train the regression model, calculate evaluation metrics, and generate the corresponding graphs.

## Reproducibility

The source code is provided to support transparency and reproducibility of the computational methodology described in the research paper.
