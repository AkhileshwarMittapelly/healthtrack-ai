"""Mock dataset generator.

Each condition has a profile: P(symptom | condition). Rows are sampled from those
probabilities plus a small background noise rate, so the data is learnable but not
trivially separable. This is FICTIONAL data for a demo, not medical data.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from app.config import DATASET_PATH, LABEL_COLUMN

PROFILES: dict[str, dict[str, float]] = {
    "Common Cold": {"runny_nose": .9, "sneezing": .8, "congestion": .8, "sore_throat": .7,
                    "cough": .6, "fatigue": .4, "headache": .3, "fever": .15},
    "Influenza": {"fever": .9, "body_aches": .9, "fatigue": .85, "chills": .8, "cough": .75,
                  "headache": .7, "loss_of_appetite": .5, "sore_throat": .4},
    "COVID-19": {"cough": .8, "fatigue": .8, "fever": .7, "loss_of_smell": .6, "body_aches": .6,
                 "headache": .5, "shortness_of_breath": .4, "sore_throat": .4,
                 "loss_of_appetite": .4},
    "Allergic Rhinitis": {"sneezing": .9, "itchy_eyes": .85, "runny_nose": .85, "congestion": .7,
                          "cough": .3, "headache": .2},
    "Migraine": {"headache": .98, "light_sensitivity": .85, "nausea": .7, "dizziness": .4,
                 "blurred_vision": .4, "vomiting": .3},
    "Gastroenteritis": {"diarrhea": .9, "nausea": .85, "vomiting": .8, "abdominal_pain": .8,
                        "loss_of_appetite": .6, "fever": .4, "fatigue": .4, "headache": .2},
    "Urinary Tract Infection": {"burning_urination": .9, "frequent_urination": .9,
                                "abdominal_pain": .4, "fever": .25, "fatigue": .2},
    "Asthma": {"wheezing": .9, "shortness_of_breath": .85, "cough": .7, "chest_pain": .35,
               "fatigue": .2},
    "Type 2 Diabetes": {"excessive_thirst": .85, "frequent_urination": .85, "fatigue": .7,
                        "blurred_vision": .5, "dizziness": .15},
    "Strep Throat": {"sore_throat": .95, "fever": .7, "headache": .4, "body_aches": .3,
                     "nausea": .2, "abdominal_pain": .2, "rash": .15},
    "Dengue Fever": {"fever": .95, "joint_pain": .85, "headache": .8, "body_aches": .8,
                     "fatigue": .6, "rash": .5, "nausea": .5, "vomiting": .3},
    "Pneumonia": {"cough": .9, "fever": .8, "shortness_of_breath": .7, "chest_pain": .6,
                  "chills": .6, "fatigue": .6},
}

BACKGROUND_NOISE = 0.02


def symptom_columns() -> list[str]:
    return sorted({s for profile in PROFILES.values() for s in profile})


def generate(path: Path = DATASET_PATH, rows_per_condition: int = 80, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    columns = symptom_columns()
    records = []
    for condition, profile in PROFILES.items():
        probs = np.array([profile.get(c, BACKGROUND_NOISE) for c in columns])
        count = 0
        while count < rows_per_condition:
            row = (rng.random(len(columns)) < probs).astype(int)
            if row.sum() == 0:  # a patient with no symptoms is not a useful training row
                continue
            records.append([*row, condition])
            count += 1
    df = pd.DataFrame(records, columns=[*columns, LABEL_COLUMN])
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


if __name__ == "__main__":
    print(generate().shape)
