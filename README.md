# Intelligent Disease Prediction System Using Machine Learning

A beginner-friendly Flask + scikit-learn academic prototype. It demonstrates user accounts,
symptom selection, a trained classification model, and prediction-history storage.

## 1. Requirements
- Python 3.10 or newer
- VS Code (recommended)
- Internet connection for installing Python packages

## 2. Setup (Windows)
Open Command Prompt in this project folder:

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

For macOS/Linux:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 3. Add a dataset
Place a properly licensed dataset at `data/Training.csv`.
Expected structure: symptom columns with 0/1 values and one disease/class target column.
The target should be named `prognosis` or be the last column. See `data/README.txt`.

Do not use identifiable patient records. Verify the dataset source and license. Do not claim
that a high test score means clinical accuracy.

## 4. Train the model
```bash
python train_model.py
```
The script creates `models/disease_model.joblib` and prints hold-out evaluation metrics.

## 5. Run the web app
```bash
python app.py
```
Open `http://127.0.0.1:5000` in your browser. Register, log in, and select symptoms.

## 6. Project modules
1. Registration and login
2. Symptom selection
3. Data preprocessing and model training
4. Disease-class prediction
5. General health-awareness interface
6. Prediction history

## 7. Important academic and safety limitations
- This is a learning prototype, not a medical device or diagnostic service.
- Predictions are dataset labels, not diagnoses or treatment recommendations.
- A symptom dataset may be synthetic, incomplete, biased, outdated, or clinically unsuitable.
- Do not deploy this app for real patient care without clinical validation, privacy/security
  review, and qualified medical oversight.
- Do not collect real patient information for a college demo.
- Change `SECRET_KEY`, disable debug mode, and add production security controls before deployment.

## 8. Suggested report evaluation
Include train/test split details, class distribution, confusion matrix, precision, recall,
F1-score, limitations, and a clear statement that evaluation is dataset-specific.
