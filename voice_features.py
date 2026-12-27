"""Preprocessing and feature extraction shared by train.py and app.py.

Every parameter here is copied from Final_project.ipynb. Changing one makes the
saved model invalid, so retrain with train.py after any edit.
"""
import librosa
import numpy as np
import parselmouth
from parselmouth.praat import call
from scipy.signal import butter, sosfiltfilt

SR, N_FFT, HOP, TOP_DB = 8000, 256, 64, 30
F0_MIN, F0_MAX = 75, 500


def trim_bounds(x):
    """Start and end sample of the voiced part (notebook: librosa trim, 30 dB)."""
    _, (start, end) = librosa.effects.trim(
        x, top_db=TOP_DB, frame_length=N_FFT, hop_length=HOP)
    return int(start), int(end)


def butterworth_filter(x):
    """4th-order Butterworth band-pass, 70-3500 Hz, zero phase."""
    sos = butter(4, [70, 3500], btype="bandpass", fs=SR, output="sos")
    return sosfiltfilt(sos, x)


def preprocess(x, bounds=None):
    """Filter the whole recording, then cut it at the unfiltered trim points.

    The app passes its own bounds when only part of a clip is analysed.
    """
    x = np.asarray(x, dtype=np.float64)
    start, end = bounds or trim_bounds(x)
    # The notebook stores float32 WAV files between these two steps.
    return butterworth_filter(x)[start:end].astype(np.float32)


def praat_features(y):
    """Pitch, jitter, shimmer and harmonics-to-noise ratio."""
    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=SR)
    pitch = call(snd, "To Pitch", 0.0, F0_MIN, F0_MAX)
    f = {"f0_mean": call(pitch, "Get mean", 0, 0, "Hertz"),
         "f0_sd": call(pitch, "Get standard deviation", 0, 0, "Hertz")}

    pulses = call(snd, "To PointProcess (periodic, cc)", F0_MIN, F0_MAX)
    for name in ["local", "rap", "ppq5"]:
        f[f"jitter_{name}"] = call(
            pulses, f"Get jitter ({name})", 0, 0, 0.0001, 0.02, 1.3)
    for name in ["local", "apq3", "apq5"]:
        f[f"shimmer_{name}"] = call(
            [snd, pulses], f"Get shimmer ({name})", 0, 0, 0.0001, 0.02, 1.3, 1.6)

    harmonicity = call(snd, "To Harmonicity (cc)", 0.01, F0_MIN, 0.1, 1.0)
    f["hnr"] = call(harmonicity, "Get mean", 0, 0)
    return f


def mfcc_features(y):
    """Mean and SD of 13 MFCCs and of their frame-to-frame change."""
    m = librosa.feature.mfcc(y=y.astype(np.float32), sr=SR, n_mfcc=13,
                             n_fft=N_FFT, hop_length=HOP, n_mels=40)
    d = librosa.feature.delta(m)
    f = {}
    for name, mat in [("mfcc", m), ("dmfcc", d)]:
        for i in range(13):
            f[f"{name}{i + 1}_mean"] = float(mat[i].mean())
            f[f"{name}{i + 1}_sd"] = float(mat[i].std())
    return f


def extract_features(y):
    """All 61 voice features from an already preprocessed 8 kHz signal."""
    return {**praat_features(y), **mfcc_features(y)}
