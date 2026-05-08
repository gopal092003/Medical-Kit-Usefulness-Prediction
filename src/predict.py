import pandas as pd


def predict(model, X_test):
    return model.predict(X_test)


def create_submission(test_df, predictions):
    submission = pd.DataFrame({
        'ID': test_df['ID'],
        'Target': predictions
    })
    return submission