import os
import joblib
import pandas as pd

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    session
)

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

from flask_sqlalchemy import SQLAlchemy


# =====================================
# 1. APPLICATION CONFIGURATION
# =====================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "disease_model.joblib"
)

DATABASE_PATH = os.path.join(
    BASE_DIR,
    "health_app.db"
)

app = Flask(__name__)

app.config["SECRET_KEY"] = os.environ.get(
    "SECRET_KEY",
    "change-this-for-local-development"
)

app.config["SQLALCHEMY_DATABASE_URI"] = (
    "sqlite:///" + DATABASE_PATH.replace("\\", "/")
)

app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)


# =====================================
# 2. DATABASE MODELS
# =====================================

class User(db.Model):

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    username = db.Column(
        db.String(80),
        unique=True,
        nullable=False
    )

    password_hash = db.Column(
        db.String(255),
        nullable=False
    )


class PredictionHistory(db.Model):

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    user_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id"),
        nullable=False
    )

    symptoms = db.Column(
        db.Text,
        nullable=False
    )

    predicted_label = db.Column(
        db.String(120),
        nullable=False
    )

    created_at = db.Column(
        db.DateTime,
        server_default=db.func.now()
    )


# =====================================
# 3. LOAD TRAINED MODEL
# =====================================

def load_model():

    if not os.path.isfile(MODEL_PATH):

        print("Model file not found:", MODEL_PATH)

        return None

    try:

        model_bundle = joblib.load(MODEL_PATH)

        if not isinstance(model_bundle, dict):

            print("Invalid model format.")

            return None

        if "model" not in model_bundle:

            print("Model object missing.")

            return None

        if "symptoms" not in model_bundle:

            print("Symptoms list missing.")

            return None

        symptoms = model_bundle["symptoms"]

        if not isinstance(symptoms, (list, tuple)):

            print("Invalid symptoms format.")

            return None

        if len(symptoms) == 0:

            print("Symptoms list is empty.")

            return None

        if not hasattr(model_bundle["model"], "predict"):

            print("Invalid prediction model.")

            return None

        model_bundle["symptoms"] = list(symptoms)

        return model_bundle

    except Exception as error:

        print("Model loading error:", error)

        return None


# =====================================
# 4. CREATE DATABASE
# =====================================

with app.app_context():

    db.create_all()


# =====================================
# 5. HOME PAGE
# =====================================

@app.route("/")
def home():

    return render_template("index.html")


# =====================================
# 6. USER REGISTRATION
# =====================================

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        username = request.form.get(
            "username", ""
        ).strip()

        password = request.form.get(
            "password", ""
        )

        if len(username) < 3 or len(password) < 8:

            flash(
                "Username must have at least 3 characters "
                "and password must have at least 8 characters."
            )

            return redirect(url_for("register"))

        existing_user = User.query.filter_by(
            username=username
        ).first()

        if existing_user:

            flash("Username already exists.")

            return redirect(url_for("register"))

        user = User(
            username=username,
            password_hash=generate_password_hash(password)
        )

        db.session.add(user)
        db.session.commit()

        flash("Account created successfully. Please login.")

        return redirect(url_for("login"))

    return render_template("register.html")


# =====================================
# 7. USER LOGIN
# =====================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        username = request.form.get(
            "username", ""
        ).strip()

        password = request.form.get(
            "password", ""
        )

        user = User.query.filter_by(
            username=username
        ).first()

        if user and check_password_hash(
            user.password_hash,
            password
        ):

            session.clear()

            session["user_id"] = user.id

            session["username"] = user.username

            return redirect(url_for("dashboard"))

        flash("Invalid username or password.")

    return render_template("login.html")


# =====================================
# 8. USER LOGOUT
# =====================================

@app.route("/logout")
def logout():

    session.clear()

    flash("You have logged out successfully.")

    return redirect(url_for("home"))


# =====================================
# 9. DASHBOARD DATA
# =====================================

def get_dashboard_data():

    model_bundle = load_model()

    if model_bundle is None:

        symptoms = []

        flash(
            "Prediction model is unavailable. "
            "Please check the trained model."
        )

    else:

        symptoms = model_bundle["symptoms"]

    total_predictions = PredictionHistory.query.filter_by(
        user_id=session["user_id"]
    ).count()

    disease_data = db.session.query(
        PredictionHistory.predicted_label,
        db.func.count(PredictionHistory.id)
    ).filter_by(
        user_id=session["user_id"]
    ).group_by(
        PredictionHistory.predicted_label
    ).order_by(
        db.func.count(PredictionHistory.id).desc()
    ).limit(5).all()

    disease_labels = [
        item[0] for item in disease_data
    ]

    disease_counts = [
        item[1] for item in disease_data
    ]

    return (
        symptoms,
        total_predictions,
        disease_labels,
        disease_counts
    )


# =====================================
# 10. USER DASHBOARD
# =====================================

@app.route("/dashboard")
def dashboard():

    if "user_id" not in session:

        return redirect(url_for("login"))

    (
        symptoms,
        total_predictions,
        disease_labels,
        disease_counts
    ) = get_dashboard_data()

    return render_template(
        "dashboard.html",
        symptoms=symptoms,
        total_predictions=total_predictions,
        disease_labels=disease_labels,
        disease_counts=disease_counts
    )


# =====================================
# 11. SEPARATE SYMPTOMS PAGE
# =====================================

@app.route("/symptoms")
def symptoms_page():

    if "user_id" not in session:

        return redirect(url_for("login"))

    model_bundle = load_model()

    if model_bundle is None:

        flash(
            "Prediction model is unavailable. "
            "Please check your model file."
        )

        return redirect(url_for("dashboard"))

    symptoms = model_bundle["symptoms"]

    return render_template(
        "symptoms.html",
        symptoms=symptoms
    )


# =====================================
# 12. DISEASE PREDICTION
# =====================================

@app.route("/predict", methods=["POST"])
def predict():

    if "user_id" not in session:

        return redirect(url_for("login"))

    model_bundle = load_model()

    if model_bundle is None:

        flash("Prediction model is not available.")

        return redirect(url_for("symptoms_page"))

    selected = request.form.getlist("symptoms")

    if not selected:

        flash("Please select at least one symptom.")

        return redirect(url_for("symptoms_page"))

    known_symptoms = set(model_bundle["symptoms"])

    selected = [
        symptom
        for symptom in selected
        if symptom in known_symptoms
    ]

    if not selected:

        flash("No recognized symptoms selected.")

        return redirect(url_for("symptoms_page"))

    try:

        row = pd.DataFrame(
            [
                [
                    1 if symptom in selected else 0
                    for symptom in model_bundle["symptoms"]
                ]
            ],
            columns=model_bundle["symptoms"]
        )

        prediction = model_bundle["model"].predict(row)[0]

        history_record = PredictionHistory(
            user_id=session["user_id"],
            symptoms=", ".join(selected),
            predicted_label=str(prediction)
        )

        db.session.add(history_record)

        db.session.commit()

        return render_template(
            "result.html",
            prediction=prediction,
            symptoms=selected
        )

    except Exception as error:

        db.session.rollback()

        print("Prediction error:", error)

        flash("Unable to generate prediction.")

        return redirect(url_for("symptoms_page"))


# =====================================
# 13. PREDICTION HISTORY
# =====================================

@app.route("/history")
def history():

    if "user_id" not in session:

        return redirect(url_for("login"))

    records = PredictionHistory.query.filter_by(
        user_id=session["user_id"]
    ).order_by(
        PredictionHistory.created_at.desc()
    ).all()

    return render_template(
        "history.html",
        records=records
    )


# =====================================
# 14. MEDICAL CHATBOT
# =====================================

@app.route("/chatbot", methods=["GET", "POST"])
def chatbot():

    if "user_id" not in session:

        return redirect(url_for("login"))

    question = ""

    answer = ""

    if request.method == "POST":

        question = request.form.get(
            "question", ""
        ).strip()

        q = question.lower()

        if not q:

            answer = "Please enter your health question."

        elif any(term in q for term in [
            "chest pain",
            "breathing difficulty",
            "difficulty breathing",
            "can't breathe",
            "cannot breathe",
            "unconscious",
            "severe bleeding"
        ]):

            answer = (
                "EMERGENCY WARNING!\n\n"
                "Your symptoms may indicate a serious medical emergency.\n\n"
                "Please seek emergency medical attention immediately. "
                "Do not delay getting medical help."
            )

        elif "fever" in q or "temperature" in q:

            answer = (
                "FEVER - GENERAL HEALTH GUIDANCE\n\n"
                "1. Drink enough water and fluids.\n\n"
                "2. Take adequate rest.\n\n"
                "3. Monitor your body temperature.\n\n"
                "4. Wear comfortable clothing.\n\n"
                "5. Consult a qualified doctor if fever persists "
                "or worsens."
            )

        elif "headache" in q:

            answer = (
                "HEADACHE - GENERAL HEALTH GUIDANCE\n\n"
                "1. Drink enough water.\n\n"
                "2. Take proper rest.\n\n"
                "3. Avoid excessive screen time.\n\n"
                "4. Rest in a quiet place.\n\n"
                "5. Consult a doctor if severe or repeated."
            )

        elif any(term in q for term in [
            "cold",
            "sneezing",
            "runny nose"
        ]):

            answer = (
                "COMMON COLD - GENERAL HEALTH GUIDANCE\n\n"
                "1. Take adequate rest.\n\n"
                "2. Drink enough fluids.\n\n"
                "3. Maintain hand hygiene.\n\n"
                "4. Cover your mouth when coughing or sneezing.\n\n"
                "5. Consult a doctor if symptoms worsen."
            )

        elif "cough" in q:

            answer = (
                "COUGH - GENERAL HEALTH GUIDANCE\n\n"
                "1. Drink enough fluids.\n\n"
                "2. Take adequate rest.\n\n"
                "3. Avoid smoke and irritating substances.\n\n"
                "4. Consult a doctor if cough persists or worsens."
            )

        elif any(term in q for term in [
            "water",
            "hydration",
            "dehydration"
        ]):

            answer = (
                "HYDRATION SUGGESTIONS\n\n"
                "1. Drink water regularly.\n\n"
                "2. Drink fluids according to your activity "
                "and weather.\n\n"
                "3. Pay attention to signs of dehydration.\n\n"
                "4. Seek medical advice if you feel severely unwell."
            )

        elif any(term in q for term in [
            "food",
            "diet",
            "healthy eating"
        ]):

            answer = (
                "HEALTHY FOOD SUGGESTIONS\n\n"
                "1. Include fruits and vegetables in your meals.\n\n"
                "2. Eat a balanced variety of foods.\n\n"
                "3. Include suitable protein sources.\n\n"
                "4. Drink enough water.\n\n"
                "5. Limit excessive sugary and processed foods."
            )

        else:

            answer = (
                "Hello! I can provide general health information "
                "about these topics:\n\n"
                "1. Fever\n"
                "2. Headache\n"
                "3. Cold and sneezing\n"
                "4. Cough\n"
                "5. Hydration\n"
                "6. Healthy food habits\n\n"
                "Try asking: 'I have fever' or "
                "'What should I do for a headache?'\n\n"
                "For personal medical advice, consult a qualified doctor."
            )

    return render_template(
        "chatbot.html",
        question=question,
        answer=answer
    )


# =====================================
# 15. HOSPITAL FINDER
# =====================================

@app.route("/hospital-finder")
def hospital_finder():

    if "user_id" not in session:

        return redirect(url_for("login"))

    return render_template(
        "hospital_finder.html"
    )


# =====================================
# 16. HEALTH CHECK
# =====================================

@app.route("/health")
def health():

    model_bundle = load_model()

    return {
        "status": "running",
        "model_available": model_bundle is not None,
        "symptoms_count": (
            len(model_bundle["symptoms"])
            if model_bundle else 0
        )
    }


# =====================================
# 17. RUN APPLICATION
# =====================================

if __name__ == "__main__":

    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )