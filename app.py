import io
import os
import subprocess
import tempfile

import joblib
import librosa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import parselmouth
import soundfile as sf
import streamlit as st
from parselmouth.praat import call
from scipy.signal import butter, sosfiltfilt

SR, N_FFT, HOP, TOP_DB = 8000, 256, 64, 30


def butterworth_filter(x):
    sos = butter(4, [70, 3500], btype="bandpass", fs=SR, output="sos")
    return sosfiltfilt(sos, x)


def praat_features(path):
    snd = parselmouth.Sound(path)
    pitch = call(snd, "To Pitch", 0.0, 75, 500)
    f = {"f0_mean": call(pitch, "Get mean", 0, 0, "Hertz"),
         "f0_sd": call(pitch, "Get standard deviation", 0, 0, "Hertz")}
    pp = call(snd, "To PointProcess (periodic, cc)", 75, 500)
    for name in ["local", "rap", "ppq5"]:
        f[f"jitter_{name}"] = call(pp, f"Get jitter ({name})",
                                   0, 0, 0.0001, 0.02, 1.3)
    for name in ["local", "apq3", "apq5"]:
        f[f"shimmer_{name}"] = call([snd, pp], f"Get shimmer ({name})",
                                    0, 0, 0.0001, 0.02, 1.3, 1.6)
    harm = call(snd, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
    f["hnr"] = call(harm, "Get mean", 0, 0)
    return f


def mfcc_features(path):
    x, _ = sf.read(path, dtype="float32")
    m = librosa.feature.mfcc(y=x, sr=SR, n_mfcc=13, n_fft=256,
                             hop_length=64, n_mels=40)
    d = librosa.feature.delta(m)
    f = {}
    for name, mat in [("mfcc", m), ("dmfcc", d)]:
        for i in range(13):
            f[f"{name}{i+1}_mean"] = mat[i].mean()
            f[f"{name}{i+1}_sd"] = mat[i].std()
    return f


@st.cache_resource
def load_model():
    return joblib.load("model.pkl")


def read_audio(data, name):
    """Return mono 8 kHz audio. Formats other than WAV are converted with ffmpeg."""
    if not name.lower().endswith(".wav"):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "in" + os.path.splitext(name)[1])
            dst = os.path.join(tmp, "out.wav")
            with open(src, "wb") as f:
                f.write(data)
            subprocess.run(["ffmpeg", "-y", "-i", src, dst], check=True, capture_output=True)
            with open(dst, "rb") as f:
                data = f.read()
    x, sr = sf.read(io.BytesIO(data))
    if x.ndim > 1:
        x = x.mean(axis=1)
    return librosa.resample(x, orig_sr=sr, target_sr=SR) if sr != SR else x


def analyse(data, name):
    x = read_audio(data, name)
    if len(x) < 1.5 * SR or np.abs(x).max() == 0:
        raise ValueError("Please give at least 1.5 seconds of a clear, steady sound.")
    x = x / np.abs(x).max()
    _, (start, end) = librosa.effects.trim(x, top_db=TOP_DB, frame_length=N_FFT, hop_length=HOP)
    y = butterworth_filter(x)[start:end]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "a.wav")
        sf.write(path, y, SR, subtype="FLOAT")
        feats = {**praat_features(path), **mfcc_features(path)}
    bundle = load_model()
    row = pd.DataFrame([feats])[bundle["columns"]]
    if row.isna().any().any():
        raise ValueError("No steady voice was detected. Please try another recording.")
    pred = bundle["model"].predict(row.values)[0]
    score = bundle["model"].predict_proba(row.values)[0, 1]
    return y, feats, pred, score


st.set_page_config(page_title="Voice Pattern Demo", page_icon="🎙️")
st.title("Voice Pattern Demo")
st.write("Hold a steady vowel /a/ and see whether its sound pattern is closer to a "
         "Parkinson's group or a healthy group from a small research study.")

with st.container(border=True):
    steps = [("1. Find a quiet room", "Switch off fans and music."),
             ("2. Get close", "Keep the microphone a hand's width from your mouth."),
             ("3. Hold the vowel /a/", "One steady note for 3 to 5 seconds, no words.")]
    for col, (head, text) in zip(st.columns(3), steps):
        col.markdown(f"**{head}**")
        col.write(text)

mode = st.segmented_control("Input", ["Upload a file", "Record now"],
                            default="Upload a file", label_visibility="collapsed")
if mode == "Record now":
    audio = st.audio_input("Record a steady vowel /a/")
else:
    audio = st.file_uploader("Upload a recording of a steady vowel /a/",
                             type=["wav", "mp3", "m4a", "ogg", "flac"])

result = None
if audio is not None:
    st.audio(audio)
    if st.button("Analyze", type="primary"):
        try:
            result = analyse(audio.getvalue(), audio.name or "recording.wav")
        except Exception as e:
            st.error(f"Could not analyze this recording: {e}")

if result:
    y, feats, pred, score = result
    if pred == 1:
        st.warning("**Closer to the Parkinson's group** in this study.")
    else:
        st.success("**Closer to the healthy group** in this study.")
    st.metric("Model score (Parkinson's pattern)", f"{score:.0%}")
    st.caption("The decision cut-off was tuned during training, so it is not exactly 50%.")

signal_tab, feature_tab, about_tab = st.tabs(["Signal", "Features", "About"])
with signal_tab:
    if result:
        fig, (a, b) = plt.subplots(2, 1, figsize=(8, 5))
        a.plot(np.arange(len(y)) / SR, y, linewidth=0.5)
        a.set(title="Filtered waveform", xlabel="Time (s)", ylabel="Amplitude")
        b.specgram(y, NFFT=256, Fs=SR, noverlap=192)
        b.set(title="Spectrogram", xlabel="Time (s)", ylabel="Frequency (Hz)")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.caption("Analyze a recording to see this.")
with feature_tab:
    if result:
        cols = st.columns(4)
        cols[0].metric("Pitch", f"{feats['f0_mean']:.0f} Hz")
        cols[1].metric("Jitter", f"{feats['jitter_local']:.2%}")
        cols[2].metric("Shimmer", f"{feats['shimmer_local']:.2%}")
        cols[3].metric("HNR", f"{feats['hnr']:.1f} dB")
        st.dataframe(pd.DataFrame({"Feature": list(feats), "Value": [float(v) for v in feats.values()]}),
                     hide_index=True)
    else:
        st.caption("Analyze a recording to see this.")
with about_tab:
    st.markdown("""
- **Data:** 81 recordings (40 Parkinson's, 41 healthy), Prior et al. (2023), Figshare, CC BY 4.0.
- **Method:** Butterworth filter, 61 voice features, Logistic Regression.
- **Cross-validated AUC:** about 0.80. Age alone gave 0.86, so age affects the results.
- **Recordings:** phone or MP3/M4A audio may differ from the study data.
""")

st.caption("University research demo. This is not a medical diagnosis.")
