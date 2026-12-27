"""Fit the final model (Butterworth + Logistic Regression) on all 81 recordings.

    python train.py              check features, fit, save model/
    python train.py --check-cv   also repeat the notebook's nested CV (AUC 0.795)

Age, sex and duration are never read into the model.
"""
import argparse
import hashlib
import json
import os
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import soundfile as sf
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, TunedThresholdClassifierCV)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from voice_features import SR, extract_features, preprocess

ROOT = Path(__file__).resolve().parent
DATA, OUT = ROOT / "data", ROOT / "model"
WORKERS = min(4, os.cpu_count() or 1)

# Figshare article 23849127: name -> (file id, MD5)
FILES = {
    "Demographics_age_sex.xlsx": (41836707, "15bfde0fcb441c55dcd2fc3138c3a672"),
    "PD_AH.zip": (41836710, "2e525e419abdad509e5cbf201e30ef36"),
    "HC_AH.zip": (41836713, "55fd33d365380372dcfbae4f7f520246"),
}

# Group means printed by the notebook for the Butterworth version (cell 22)
NOTEBOOK = {
    "HC": {"f0_mean": 158.6289, "jitter_local": 0.0063, "shimmer_local": 0.0701, "hnr": 17.7369},
    "PD": {"f0_mean": 185.0593, "jitter_local": 0.0061, "shimmer_local": 0.0668, "hnr": 18.0876},
}
TOLERANCE = {"f0_mean": 0.05, "jitter_local": 0.0001, "shimmer_local": 0.0001, "hnr": 0.01}

inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=1)
outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
GRID = {"model__C": [0.01, 0.1, 1], "select__k": [5, 10, 20]}


def get_data():
    """Download and unpack the dataset if it is not already in data/."""
    DATA.mkdir(exist_ok=True)
    for name, (file_id, md5) in FILES.items():
        path = DATA / name
        if not path.exists():
            print("downloading", name)
            url = f"https://ndownloader.figshare.com/files/{file_id}"
            with urllib.request.urlopen(url, timeout=300) as r:
                path.write_bytes(r.read())
        if hashlib.md5(path.read_bytes()).hexdigest() != md5:
            raise SystemExit(f"{path} is damaged. Delete it and run train.py again.")
    for name in ("HC_AH", "PD_AH"):
        folder = DATA / name
        if len(wav_files(folder)) != (41 if name == "HC_AH" else 40):
            with zipfile.ZipFile(DATA / f"{name}.zip") as z:
                z.extractall(folder)


def wav_files(folder):
    # Sorted like the notebook on Linux, so the CV splits are identical.
    files = [p for p in folder.rglob("*.wav") if "__MACOSX" not in p.parts]
    return sorted(files, key=lambda p: p.relative_to(DATA).as_posix())


def features_of(path):
    x, sr = sf.read(path)
    assert sr == SR and x.ndim == 1, path
    y = preprocess(x)
    return {"Sample ID": Path(path).stem, "seconds": len(y) / SR, **extract_features(y)}


def load_features():
    labels = pd.read_excel(DATA / "Demographics_age_sex.xlsx", sheet_name=0,
                           usecols=["Sample ID", "Label"])
    labels["Label"] = labels["Label"].replace({"PwPD": "PD"})
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(features_of, wav_files(DATA), chunksize=6))
    df = pd.DataFrame(rows).merge(labels, on="Sample ID", validate="one_to_one")
    assert len(df) == len(labels) == 81
    return df


def check_against_notebook(df):
    means = df.groupby("Label")[list(TOLERANCE)].mean()
    print("\nFeature check (this script vs notebook)")
    ok = True
    for group, expected in NOTEBOOK.items():
        for name, want in expected.items():
            got = means.loc[group, name]
            good = abs(got - want) <= TOLERANCE[name]
            ok &= good
            print(f"  {group} {name:14s} {got:9.4f}  {want:9.4f}  {'ok' if good else 'MISMATCH'}")
    if not ok:
        raise SystemExit("Features do not match the notebook. Model not saved.")


def tune(X, y):
    """The notebook's inner procedure: grid search, then threshold tuning."""
    pipe = Pipeline([("scale", StandardScaler()), ("select", SelectKBest(f_classif)),
                     ("model", LogisticRegression(max_iter=5000))])
    search = GridSearchCV(pipe, GRID, cv=inner, scoring="roc_auc").fit(X, y)
    clf = TunedThresholdClassifierCV(search.best_estimator_, scoring="balanced_accuracy",
                                     cv=inner, response_method="predict_proba").fit(X, y)
    return clf, search.best_params_


def one_fold(args):
    X, y, tr, te = args
    clf, _ = tune(X[tr], y[tr])
    return te, clf.estimator_.predict_proba(X[te])[:, 1], clf.predict(X[te])


def nested_cv(X, y):
    jobs = [(X, y, tr, te) for tr, te in outer.split(X, y)]
    scores, preds = np.zeros((10, len(y))), np.zeros((10, len(y)))
    with ProcessPoolExecutor(WORKERS) as pool:
        for i, (te, s, p) in enumerate(pool.map(one_fold, jobs, chunksize=5)):
            scores[i // 5, te], preds[i // 5, te] = s, p
    return scores, preds


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--check-cv", action="store_true")
    args = args.parse_args()

    get_data()
    df = load_features()
    check_against_notebook(df)

    names = [c for c in df.columns if c not in ("Sample ID", "Label", "seconds")]
    X, y = df[names].values, (df.Label == "PD").astype(int).values
    clf, params = tune(X, y)
    pipe, threshold = clf.estimator_, float(clf.best_threshold_)
    chosen = [n for n, keep in zip(names, pipe["select"].get_support()) if keep]
    print(f"\nFinal model: {params}, threshold {threshold:.4f}\nUses: {', '.join(chosen)}")

    info = {
        "features": names,
        "selected": chosen,
        "threshold": threshold,
        "params": params,
        "max_seconds": float(df.seconds.max()),
        "min": df[names].min().to_dict(),
        "max": df[names].max().to_dict(),
        "median_HC": df[df.Label == "HC"][names].median().to_dict(),
        "median_PD": df[df.Label == "PD"][names].median().to_dict(),
        "sklearn": sklearn.__version__,
    }
    OUT.mkdir(exist_ok=True)
    joblib.dump(pipe, OUT / "model.joblib")
    (OUT / "model_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    df.to_csv(OUT / "training_features.csv", index=False)
    print("Saved to", OUT)

    if args.check_cv:
        scores, preds = nested_cv(X, y)
        auc = np.mean([roc_auc_score(y, s) for s in scores])
        acc = np.mean([accuracy_score(y, p) for p in preds])
        print(f"\nNested CV: AUC {auc:.3f} (notebook 0.795), accuracy {acc:.3f} (notebook 0.768)")
        print(f"Score change between repeats, median SD: {np.median(scores.std(0)):.4f}")


if __name__ == "__main__":
    main()
