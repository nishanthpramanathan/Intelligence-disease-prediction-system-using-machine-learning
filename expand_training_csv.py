import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_PATH = os.path.join(
    BASE_DIR, "data", "Training.csv"
)

OUTPUT_PATH = os.path.join(
    BASE_DIR, "data", "Training_70_symptoms_template.csv"
)

# 50 additional symptoms
new_symptoms = [
    "blurred_vision",
    "excessive_hunger",
    "excessive_thirst",
    "frequent_urination",
    "back_pain",
    "neck_pain",
    "diarrhea",
    "constipation",
    "sore_throat",
    "swollen_lymph_nodes",
    "loss_of_appetite",
    "yellowish_skin",
    "dark_urine",
    "palpitations",
    "anxiety",
    "restlessness",
    "nasal_congestion",
    "burning_micturition",
    "swelling_of_joints",
    "muscle_weakness",
    "red_eyes",
    "ear_pain",
    "mouth_ulcers",
    "hair_loss",
    "acidity",
    "indigestion",
    "irritability",
    "depression",
    "polyuria",
    "polydipsia",
    "photophobia",
    "sinus_pressure",
    "runny_nose",
    "sweating",
    "chills",
    "skin_peeling",
    "blistering",
    "cramps",
    "difficulty_swallowing",
    "difficulty_concentrating",
    "joint_stiffness",
    "eye_pain",
    "dry_skin",
    "excessive_thirst_at_night",
    "lower_back_pain",
    "abdominal_swelling",
    "loss_of_smell",
    "loss_of_taste",
    "difficulty_breathing",
    "frequent_headache"
]

# Load existing dataset
df = pd.read_csv(INPUT_PATH)

# Add 50 blank columns
for symptom in new_symptoms:
    if symptom not in df.columns:
        df[symptom] = pd.NA

# Save as a new file
df.to_csv(OUTPUT_PATH, index=False)

print("New dataset template created!")
print("Original symptoms:", 20)
print("Additional symptoms:", len(new_symptoms))
print("Total symptoms:", len(df.columns) - 1)
print("Total columns including prognosis:", len(df.columns))
print("Disease column:", df.columns[-1])
print("Saved at:", OUTPUT_PATH)