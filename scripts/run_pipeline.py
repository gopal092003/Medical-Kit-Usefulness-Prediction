import warnings
warnings.filterwarnings('ignore')

from src.data import load_data
from src.preprocess import preprocess
from src.model import get_model
from src.train import run_cv, train_model
from src.predict import predict, create_submission


def main():
    # ================= LOAD DATA =================
    train, test = load_data()

    print(f"Train shape: {train.shape}")
    print(f"Test shape:  {test.shape}")
    print("\nTarget Distribution:")
    print(train['Target'].value_counts(normalize=True).round(4) * 100)

    # ================= PREPROCESS =================
    train_processed = preprocess(train, is_train=True)
    test_processed = preprocess(test, is_train=False)

    print("Preprocessing completed successfully!")
    print("Train shape after preprocessing:", train_processed.shape)
    print("Test shape after preprocessing:", test_processed.shape)

    # ================= FEATURES =================
    X = train_processed.drop(['Target', 'ID'], axis=1, errors='ignore')
    y = train_processed['Target']
    X_test = test_processed.drop(['ID'], axis=1, errors='ignore')

    print("Final Training Feature Shape:", X.shape)
    print("Final Test Feature Shape:", X_test.shape)

    # ================= MODEL =================
    model = get_model()

    # Cross-validation
    scores = run_cv(model, X, y)
    print("\nCV ROC-AUC Scores:", scores)
    print("Mean CV Score:", scores.mean())

    # Train full model
    model = train_model(model, X, y)

    # ================= PREDICTION =================
    predictions = predict(model, X_test)

    submission = create_submission(test, predictions)
    submission.to_csv("outputs/submission.csv", index=False)

    print("Submission file created successfully!")
    print("Submission Shape:", submission.shape)
    print("\nPrediction Distribution:")
    print(submission['Target'].value_counts(normalize=True) * 100)


if __name__ == "__main__":
    main()