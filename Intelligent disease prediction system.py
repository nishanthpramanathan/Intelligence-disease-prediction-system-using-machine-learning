import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "Training.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "disease_model.joblib")

def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError("Training.csv not found")

    df = pd.read_csv(DATA_PATH)

    target_col = "prognosis" if "prognosis" in df.columns else df.columns[-1]

    df = df.dropna(subset=[target_col])

    X = df.drop(columns=[target_col])
    y = df[target_col].astype(str)

    X = X.apply(pd.to_numeric, errors="coerce").fillna(0)
    X = (X > 0).astype(int)

    if X.shape[1] < 2 or y.nunique() < 2:
        raise ValueError("Dataset needs at least 2 symptoms and 2 diseases.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, pred))
    print(classification_report(y_test, pred, zero_division=0))

    model_dir = os.path.dirname(MODEL_PATH)
    os.makedirs(model_dir, exist_ok=True)

    joblib.dump(
        {"model": model, "symptoms": list(X.columns)},
        MODEL_PATH
    )

    print("Saved model to:", MODEL_PATH)


if __name__== "__main__":
    main()