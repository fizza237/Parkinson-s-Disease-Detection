"""Turn an uploaded recording into a score, a label and an explanation."""
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from audio_input import Checked, check, decode
from voice_features import extract_features, preprocess

MODEL_DIR = Path(__file__).resolve().parent / "model"
# Cross-validated accuracy was 67% within this distance of the threshold, 83% beyond.
MARGIN = 0.03
# Leaving one training recording out, 95% had at most 5 of 61 features out of range.
MAX_OUTSIDE = 5


@dataclass
class Result:
    checked: Checked
    filtered: np.ndarray    # the analysed part after the Butterworth filter
    features: dict
    score: float
    label: str              # "PD", "HC" or "borderline"
    effects: pd.Series      # push of each used feature, positive = towards PD
    outside: list           # features outside the training range


def load_model():
    info = json.loads((MODEL_DIR / "model_info.json").read_text(encoding="utf-8"))
    return joblib.load(MODEL_DIR / "model.joblib"), info


def analyse(data, pipe, info):
    checked = check(decode(data), info["max_seconds"])
    filtered = preprocess(checked.audio, (checked.start, checked.end))
    features = extract_features(filtered)
    X = np.array([[features[n] for n in info["features"]]])
    if not np.isfinite(X).all():
        raise ValueError("a feature could not be measured")

    score = float(pipe.predict_proba(X)[0, 1])
    if abs(score - info["threshold"]) < MARGIN:
        label = "borderline"
    else:
        label = "PD" if score >= info["threshold"] else "HC"

    scaled = pipe["select"].transform(pipe["scale"].transform(X))[0]
    effects = pd.Series(scaled * pipe["model"].coef_[0], index=info["selected"])
    effects = effects.reindex(effects.abs().sort_values(ascending=False).index)

    outside = [n for n in info["features"]
               if not info["min"][n] <= features[n] <= info["max"][n]]
    if set(outside) & set(info["selected"]) or len(outside) > MAX_OUTSIDE:
        checked.warnings.append(
            "Some measurements fall outside anything in the 81 training "
            "recordings, so the model is guessing beyond what it has seen.")
    return Result(checked, filtered, features, score, label, effects, outside)


def describe(name):
    """Plain-language name of a feature."""
    fixed = {
        "f0_mean": "Average pitch (Hz)", "f0_sd": "Pitch variation (Hz)",
        "jitter_local": "Jitter: uneven timing",
        "jitter_rap": "Jitter over 3 cycles", "jitter_ppq5": "Jitter over 5 cycles",
        "shimmer_local": "Shimmer: uneven loudness",
        "shimmer_apq3": "Shimmer over 3 cycles", "shimmer_apq5": "Shimmer over 5 cycles",
        "hnr": "Voice clarity, HNR (dB)",
    }
    if name in fixed:
        return fixed[name]
    base, stat = name.rsplit("_", 1)
    band = int(base.split("mfcc")[1])
    part = ("Overall energy" if band == 1 else "Broad tone" if band <= 4
            else "Mid tone" if band <= 8 else "Fine tone")
    if band > 1:
        part += f" {band}"
    if base.startswith("d"):
        return part + (": speed of change" if stat == "sd" else ": drift")
    return part + (": variation" if stat == "sd" else ": average")
