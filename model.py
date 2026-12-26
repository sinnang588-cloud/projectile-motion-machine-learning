# model.py

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

from config import TEST_SIZE, RANDOM_STATE, N_ESTIMATORS

def train_model(df):

    X = df[["velocity","angle","height0","time"]]

    y = df[["x","y"]]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    model = RandomForestRegressor(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    return model, X_test, y_test, predictions