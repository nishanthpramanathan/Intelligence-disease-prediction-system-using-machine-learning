import os
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "data", "Training.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "disease_model.joblib")


def main():

    # Check dataset
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            "Training.csv not found inside the data folder."
        )

    # Load dataset
    df = pd.read_csv(DATA_PATH)

    # Remove extra spaces from column names
    df.columns = df.columns.str.strip()

    # Find target column
    target_col = (
        "prognosis" if "prognosis" in df.columns else df.columns[-1]
    )

    # Remove rows without disease name
    df = df.dropna(subset=[target_col])

    # Separate symptoms and disease
    X = df.drop(columns=[target_col])
    y = df[target_col].astype(str).str.strip()

    # Convert symptoms into 0 and 1
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0)
    X = (X > 0).astype(int)

    # Remove duplicate symptom columns
    X = X.loc[:, ~X.columns.duplicated()]

    # Validate dataset
    if X.shape[1] < 2:
        raise ValueError("Dataset must contain at least 2 symptoms.")

    if y.nunique() < 2:
        raise ValueError("Dataset must contain at least 2 diseases.")

    if len(df) < 2:
        raise ValueError("Dataset must contain at least 2 rows.")

    print("\nDataset loaded successfully!")
    print("Total records:", len(df))
    print("Total symptoms:", X.shape[1])
    print("Total diseases:", y.nunique())

    # Train model
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )

    # Use test split only when each disease has enough samples
    class_counts = y.value_counts()

    if class_counts.min() >= 2 and len(df) >= 5:

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        print(
            "\nModel Accuracy:",
            accuracy_score(y_test, predictions)
        )

        print("\nClassification Report:")

        print(
            classification_report(
                y_test,
                predictions,
                zero_division=0
            )
        )

    else:
        print("\nWarning: Some diseases have very few records.")
        print("Training with all available records.")
        print("Accuracy evaluation skipped.")

    # Train final model using all records
    model.fit(X, y)

    # Create models folder
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    # Save model and symptom list
    joblib.dump(
        {
            "model": model,
            "symptoms": list(X.columns)
        },
        MODEL_PATH
    )

    print("\nModel training completed!")
    print("Total symptoms:", len(X.columns))
    print("Total diseases:", y.nunique())
    print("Model saved at:", MODEL_PATH)


if __name__ == "__main__":
    main()