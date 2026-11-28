"""Symptom text normalisation: turns whatever the user typed into model vocabulary tokens."""
import re

# Common phrases mapped to the dataset's column names.
SYNONYMS = {
    "temperature": "fever",
    "high_temperature": "fever",
    "tired": "fatigue",
    "tiredness": "fatigue",
    "exhaustion": "fatigue",
    "head_ache": "headache",
    "throwing_up": "vomiting",
    "puking": "vomiting",
    "loose_motions": "diarrhea",
    "diarrhoea": "diarrhea",
    "stomach_pain": "abdominal_pain",
    "stomach_ache": "abdominal_pain",
    "tummy_ache": "abdominal_pain",
    "belly_pain": "abdominal_pain",
    "stuffy_nose": "congestion",
    "blocked_nose": "congestion",
    "nasal_congestion": "congestion",
    "breathlessness": "shortness_of_breath",
    "difficulty_breathing": "shortness_of_breath",
    "short_of_breath": "shortness_of_breath",
    "chest_tightness": "chest_pain",
    "muscle_pain": "body_aches",
    "body_ache": "body_aches",
    "body_pain": "body_aches",
    "aching_joints": "joint_pain",
    "itching_eyes": "itchy_eyes",
    "watery_eyes": "itchy_eyes",
    "skin_rash": "rash",
    "thirsty": "excessive_thirst",
    "increased_thirst": "excessive_thirst",
    "peeing_often": "frequent_urination",
    "painful_urination": "burning_urination",
    "sensitivity_to_light": "light_sensitivity",
    "photophobia": "light_sensitivity",
    "no_appetite": "loss_of_appetite",
    "lost_appetite": "loss_of_appetite",
    "cant_smell": "loss_of_smell",
    "dizzy": "dizziness",
    "sneeze": "sneezing",
    "coughing": "cough",
}


def normalize(text: str) -> str:
    """'  Sore Throat! ' -> 'sore_throat'."""
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def canonical(text: str) -> str:
    token = normalize(text)
    return SYNONYMS.get(token, token)


def split_input(raw: str) -> list[str]:
    """Split a comma/semicolon/newline separated string into non-empty items."""
    return [part.strip() for part in re.split(r"[,;\n]+", raw) if part.strip()]
