"""Streamlit app: is a steady "ahhh" closer to the Parkinson's or healthy group?"""
import hashlib
import logging

import librosa
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from audio_input import AudioError
from predict import MARGIN, analyse, describe, load_model
from voice_features import HOP, N_FFT, SR

DISCLAIMER = "Research demo, not a medical diagnosis."
TYPES = ["wav", "mp3", "m4a", "ogg", "flac"]

st.set_page_config(page_title="Voice Pattern Demo", page_icon=":material/graphic_eq:",
                   layout="centered")

DARK = st.context.theme.type == "dark"
HC, PD_ = ("#338ced", "#e76624") if DARK else ("#257de0", "#f47230")
INK, MUTED = ("#e8ecf1", "#a3adba") if DARK else ("#1b2430", "#5b6675")
SURFACE, GRID = ("#14181f", "#2c3440") if DARK else ("#ffffff", "#e3e8ee")
BLUES = (["#14181f", "#0e3d7e", "#2370cd", "#84b9f3", "#e6f1fe"] if DARK
         else ["#ffffff", "#cce3fd", "#6aabf1", "#2370cd", "#0b2f63"])

st.html(f"""<style>
.block-container {{ max-width: 780px; padding-top: 3rem; }}
.lead {{ color: {MUTED}; font-size: 1.05rem; margin: -0.6rem 0 0.4rem; }}
.steps {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.2rem; }}
.steps b {{ display: block; margin-bottom: .15rem; }}
.steps span {{ color: {MUTED}; font-size: .92rem; }}
.verdict {{ font-size: 1.55rem; font-weight: 650; line-height: 1.25; margin: 0; }}
.note {{ color: {MUTED}; font-size: .95rem; margin: .35rem 0 0; }}
.disclaimer {{ display: inline-block; margin-top: .7rem; padding: .25rem .7rem;
  border: 1px solid {MUTED}; border-radius: 99px; font-size: .88rem; font-weight: 600; }}
.track {{ position: relative; height: 12px; border-radius: 6px; margin: 3.2rem 0 2.9rem;
  background: {GRID}; }}
.band {{ position: absolute; top: 0; height: 100%; background: {MUTED}; opacity: .45; }}
.cut {{ position: absolute; top: -6px; width: 2px; height: 24px; background: {INK}; }}
.dot {{ position: absolute; top: -4px; width: 20px; height: 20px; margin-left: -10px;
  border-radius: 50%; border: 2px solid {SURFACE}; box-sizing: border-box; }}
.tag {{ position: absolute; transform: translateX(-50%); white-space: nowrap;
  font-size: .88rem; }}
.ends {{ position: absolute; top: 20px; font-size: .85rem; color: {MUTED}; }}
.why {{ display: grid; grid-template-columns: 1fr auto; gap: .15rem 1rem;
  padding: .6rem 0; border-top: 1px solid {GRID}; }}
.why small {{ color: {MUTED}; font-size: .88rem; grid-column: 1 / -1; }}
.key {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%;
  margin-right: .4rem; }}
@media (max-width: 600px) {{ .steps {{ grid-template-columns: 1fr; gap: .7rem; }} }}
</style>""")


@st.cache_resource(show_spinner=False)
def model():
    return load_model()


# ------------------------------------------------------------------ charts

def style(fig, height, **layout):
    fig.update_layout(
        height=height, margin=dict(l=70, r=10, t=10, b=50), font=dict(color=INK, size=13),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0), **layout)
    fig.update_xaxes(gridcolor=GRID, zeroline=False, tickfont_color=MUTED, title_font_color=MUTED)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont_color=MUTED, title_font_color=MUTED)
    return fig


def show(fig, key):
    st.plotly_chart(fig, width="stretch", theme=None, key=key,
                    config={"displayModeBar": False})


def waveform(c):
    step = max(len(c.audio) // 1500, 1)
    n = len(c.audio) // step * step
    blocks = c.audio[:n].reshape(-1, step)
    line = np.column_stack([blocks.min(1), blocks.max(1)]).ravel()
    t = np.repeat(np.arange(len(blocks)) * step / SR, 2)
    fig = go.Figure(go.Scatter(x=t, y=line, mode="lines", line=dict(color=HC, width=1),
                               hovertemplate="%{x:.2f} s<extra></extra>"))
    fig.add_vrect(x0=c.start / SR, x1=c.end / SR, fillcolor=MUTED, opacity=0.14, line_width=0)
    return style(fig, 210, xaxis_title="Time (s)", yaxis_title="Amplitude")


def spectrogram(y):
    S = librosa.amplitude_to_db(
        np.abs(librosa.stft(y.astype(np.float32), n_fft=N_FFT, hop_length=HOP)), ref=1.0)
    fig = go.Figure(go.Heatmap(
        z=S, x=np.arange(S.shape[1]) * HOP / SR, y=np.linspace(0, SR / 2, S.shape[0]),
        zmin=-60, zmax=30, colorscale=BLUES,
        colorbar=dict(title="dB", thickness=10, outlinewidth=0, tickfont_color=MUTED),
        hovertemplate="%{x:.2f} s, %{y:.0f} Hz: %{z:.0f} dB<extra></extra>"))
    return style(fig, 260, xaxis_title="Time (s)", yaxis_title="Frequency (Hz)")


def comparison(r, pipe, info):
    names = info["selected"][::-1]
    scale = pipe["scale"]
    pos = [info["features"].index(n) for n in names]

    def z(values):
        return [(values[n] - scale.mean_[p]) / scale.scale_[p] for n, p in zip(names, pos)]

    fig = go.Figure()
    for title, values, color, symbol, size in [
            ("Healthy median", info["median_HC"], HC, "circle", 11),
            ("Parkinson's median", info["median_PD"], PD_, "square", 11),
            ("Your recording", r.features, INK, "diamond", 14)]:
        fig.add_scatter(
            x=z(values), y=[describe(n) for n in names], mode="markers", name=title,
            marker=dict(color=color, symbol=symbol, size=size, line=dict(color=SURFACE, width=2)),
            customdata=[values[n] for n in names],
            hovertemplate="%{y}<br>" + title + ": %{customdata:.2f}<extra></extra>")
    fig = style(fig, 430)
    fig.update_yaxes(automargin=True)
    return fig


# ------------------------------------------------------------------ result

def show_quality(r):
    c = r.checked
    with st.container(border=True):
        st.markdown("#### Quality check")
        facts = (f"{c.voiced_seconds:.1f} s of voice found, {(c.end - c.start) / SR:.1f} s "
                 f"analysed, estimated signal-to-noise {c.snr:.0f} dB.")
        if c.warnings:
            st.markdown(f":material/warning: **Usable, with caution.** {facts}")
            for w in c.warnings:
                st.warning(w)
        else:
            st.markdown(f":material/check_circle: **Good recording.** {facts}")


def show_result(r, pipe, info):
    cut = info["threshold"]
    title, color = {
        "PD": ("Voice pattern closer to the Parkinson's group", PD_),
        "HC": ("Voice pattern closer to the healthy group", HC),
        "borderline": ("Borderline", MUTED)}[r.label]
    side = "above" if r.score >= cut else "below"
    note = (f"The score is within {MARGIN:.2f} of the threshold, too close to call either way."
            if r.label == "borderline" else
            f"The score is {abs(r.score - cut):.2f} {side} the threshold.")
    with st.container(border=True):
        st.html(f"""
<p class="verdict">{title}</p>
<p class="note">{note}</p>
<div class="disclaimer">{DISCLAIMER}</div>
<div class="track" role="img" aria-label="Score {r.score:.2f}, threshold {cut:.2f}">
  <div class="band" style="left:{(cut - MARGIN) * 100}%;width:{MARGIN * 200}%"></div>
  <div class="cut" style="left:{cut * 100}%"></div>
  <div class="tag" style="left:{cut * 100}%;top:20px">threshold {cut:.2f}</div>
  <div class="dot" style="left:{r.score * 100}%;background:{color}"></div>
  <div class="tag" style="left:{min(max(r.score * 100, 8), 92)}%;top:-32px"><b>score {r.score:.2f}</b></div>
  <div class="ends" style="left:0">Healthy</div>
  <div class="ends" style="right:0">Parkinson's</div>
</div>
<p class="note">The score is the model's output from 0 to 1. It is not the chance of having
Parkinson's. The grey band is the borderline zone.</p>""")

        st.markdown("##### What influenced this result most")
        rows = ""
        for name, push in r.effects.head(3).items():
            to_pd = push > 0
            average = pipe["scale"].mean_[info["features"].index(name)]
            more = r.features[name] > average
            rows += (f'<div class="why"><div>{describe(name)}</div>'
                     f'<div><i class="key" style="background:{PD_ if to_pd else HC}"></i>'
                     f'towards {"Parkinson’s" if to_pd else "healthy"}</div>'
                     f'<small>{"Higher" if more else "Lower"} than the training average of {average:.2f}: yours '
                     f'{r.features[name]:.2f}, healthy median {info["median_HC"][name]:.2f}, '
                     f"Parkinson’s median {info['median_PD'][name]:.2f}</small></div>")
        st.html(rows)
        st.caption("\"Mid tone\" and \"fine tone\" describe the texture of the sound, apart "
                   "from pitch and loudness. All ten measurements the model uses describe how much that "
                   "texture moves while the \"ahhh\" is held.")


def signal_tab(r):
    c = r.checked
    st.markdown("**Waveform**")
    show(waveform(c), "wave")
    st.caption("The shaded part was analysed. Volume is scaled to match the training recordings.")
    st.markdown("**Before filtering**")
    show(spectrogram(c.audio[c.start:c.end]), "before")
    st.markdown("**After filtering**")
    show(spectrogram(r.filtered), "after")
    st.caption(f"{'Brighter' if DARK else 'Darker'} means louder. The filter keeps 70 to 3500 Hz, so rumble at the bottom and hiss at the top fade.")


def table(names, r, info):
    rows = []
    for n in names:
        you, hc, pd_ = r.features[n], info["median_HC"][n], info["median_PD"][n]
        rows.append({"Measurement": describe(n), "Yours": you, "Healthy median": hc,
                     "Parkinson's median": pd_,
                     "In training range": "No" if n in r.outside else "Yes"})
    df = pd.DataFrame(rows)
    fmt = {c: (lambda v: f"{v:.4f}" if abs(v) < 0.1 else f"{v:.2f}")
           for c in ["Yours", "Healthy median", "Parkinson's median"]}
    for c, f in fmt.items():
        df[c] = df[c].map(f)
    st.dataframe(df, hide_index=True, width="stretch",
                 column_config={"Measurement": st.column_config.TextColumn(width="medium")})


def features_tab(r, pipe, info):
    st.markdown("**The 10 measurements the model uses**")
    show(comparison(r, pipe, info), "compare")
    st.caption("Distance from the training average, in standard deviations. "
               "Further right means the tone moves more.")
    table(info["selected"], r, info)
    classic = [n for n in info["features"] if "mfcc" not in n]
    st.markdown("**Classic voice measures**")
    st.caption("Shown for interest. The final model did not select any of these.")
    table(classic, r, info)
    with st.expander("All other measurements"):
        table([n for n in info["features"] if n not in classic + info["selected"]], r, info)


def about_tab(info):
    st.markdown(f"""
**{DISCLAIMER}** Do not use it to decide anything about your health. If you are worried
about symptoms, talk to a doctor.

##### Method
1. The recording is converted to 8 kHz mono and scaled to full volume.
2. Silence is trimmed and a 70 to 3500 Hz Butterworth filter is applied.
3. 61 voice measurements are taken: pitch, jitter, shimmer, clarity and tone (MFCC).
4. Logistic regression on the {len(info["selected"])} most useful ones gives a score. The threshold
   is {info["threshold"]:.3f}, tuned for balanced accuracy.

Age, sex and recording length are not used.
""")
    st.markdown("##### How well it did")
    a, b, c = st.columns(3)
    a.metric("Nested-CV AUC", "0.795")
    b.metric("Accuracy", "0.768")
    c.metric("AUC from age alone", "0.857")
    st.markdown(f"""
AUC is 0.5 for guessing and 1.0 for perfect. **Age alone scored higher than the voice
model.** The Parkinson's group was about 19 years older on average (67 against 48), so
part of what the model hears may simply be an older voice. With age adjusted for, its AUC
fell to 0.674.

##### Limits
- It was trained on **81 recordings only** (41 healthy, 40 with Parkinson's), from one dataset,
  and has not been tested on any other.
- These figures come from cross-validation. The model used here was then refitted on all 81.
- Phone, laptop and studio microphones sound different from the training recordings, and
  so do noisy rooms. Either can shift the score.
- Clips longer than {info["max_seconds"]:.1f} s are cut to their steadiest 3 s. In a check on 12
  longer training clips this lowered the score by 0.07 on average and changed the side for 4.
- A cold, tiredness or a different "ahhh" can change the result.

##### Privacy
Audio is processed in this computer's memory and is never saved by the app.

##### Data
Iyer et al., *Voice Samples for Patients with Parkinson's Disease and Healthy Controls*,
[figshare 23849127](https://doi.org/10.6084/m9.figshare.23849127).
""")


# -------------------------------------------------------------------- page

def run(data, pipe, info):
    """Analyse once and remember either the result or a friendly error."""
    try:
        return "ok", analyse(data, pipe, info)
    except AudioError as e:
        return "rejected", (e.reason, e.fix)
    except Exception:
        logging.exception("analysis failed")
        return "rejected", ("Something went wrong while analysing this recording.",
                            "Try recording again, or save the file as WAV and upload that.")


def main():
    st.title("Voice Pattern Demo")
    st.html('<p class="lead">Hold a steady "ahhh" and see whether its sound pattern is closer '
            "to a Parkinson's group or a healthy group from a small research study.</p>")
    try:
        pipe, info = model()
    except Exception:
        logging.exception("model could not be loaded")
        st.error("The model is missing or damaged. Run train.py once, then reload this page.")
        return

    with st.container(border=True):
        st.html("""<div class="steps">
<div><b>1. Find a quiet room</b><span>Switch off fans and music.</span></div>
<div><b>2. Get close</b><span>Keep the microphone a hand's width from your mouth.</span></div>
<div><b>3. Say "ahhh"</b><span>One steady note for 3 to 5 seconds, no words.</span></div>
</div>""")

    source = st.segmented_control("Recording", ["Upload a file", "Record now"],
                                  default="Upload a file", required=True,
                                  label_visibility="collapsed")
    if source == "Record now":
        audio = st.audio_input("Record a steady \"ahhh\"")
    else:
        audio = st.file_uploader("Upload a recording of a steady \"ahhh\"", type=TYPES)

    state = st.session_state
    outcome = None
    if audio is None:
        state.pop("outcome", None)
    else:
        data = audio.getvalue()
        key = hashlib.sha256(data).hexdigest()
        if source == "Upload a file":      # the recorder has its own player
            st.audio(data, format=audio.type or "audio/wav")
        if st.button("Analyze", type="primary", width="stretch"):
            with st.spinner("Listening to the recording..."):
                state.outcome = (key, *run(data, pipe, info))
        if state.get("outcome", ("",))[0] == key:
            outcome = state.outcome[1:]

    result = outcome[1] if outcome and outcome[0] == "ok" else None
    if outcome and result is None:
        reason, fix = outcome[1]
        with st.container(border=True):
            st.markdown("#### Quality check")
            st.error(f"**{reason}**\n\n{fix}")
            st.caption("No result is shown because the recording cannot be used.")
    if result:
        show_quality(result)
        show_result(result, pipe, info)

    signal, features, about = st.tabs(["Signal", "Features", "About"])
    empty = "Analyze a recording to see this."
    with signal:
        if result:
            signal_tab(result)
        else:
            st.caption(empty)
    with features:
        if result:
            features_tab(result, pipe, info)
        else:
            st.caption(empty)
    with about:
        about_tab(info)


main()
