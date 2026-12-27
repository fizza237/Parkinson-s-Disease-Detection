"""Decode an uploaded recording in memory and check that it is a usable "ahhh".

Nothing here writes to disk. The limits below were set by measuring the 81
training recordings, copies of them with added noise, and real speech.
"""
import io
import struct
import subprocess
from dataclasses import dataclass, field

import imageio_ffmpeg
import librosa
import numpy as np
import parselmouth
import soundfile as sf
from scipy.ndimage import percentile_filter
from scipy.signal import stft

from voice_features import F0_MAX, F0_MIN, HOP, N_FFT, SR, trim_bounds

MAX_READ = 60          # seconds of a long file that are looked at
MIN_VOICE = 1.5        # seconds of voice needed
WINDOW = 3.0           # seconds analysed when a clip is too long
SILENT_PEAK = 10 ** (-50 / 20)
MIN_VOICED_SHARE = 0.7  # lowest share of voiced frames in training: 0.704
MAX_TONE_SPREAD = 44   # training recordings: 10-43, speech: 45 and above
UNSURE_TONE_SPREAD = 30  # above this, pitch movement decides:
MAX_PITCH_MOVE = 0.75   # semitones. Training: up to 0.67 here, speech: 0.82 and above
MAX_HNR = 35           # training recordings: up to 23 dB, pure tones: above 40
NOISY_SNR = 9          # dB, estimated. Clips with noise added at 10 dB read below this


class AudioError(Exception):
    """A problem the user can act on: what is wrong and how to fix it."""

    def __init__(self, reason, fix):
        super().__init__(reason)
        self.reason, self.fix = reason, fix


@dataclass
class Checked:
    audio: np.ndarray      # whole clip, 8 kHz mono, peak-normalised
    start: int             # analysed part, in samples
    end: int
    voiced_seconds: float
    snr: float
    windowed: bool = False
    warnings: list = field(default_factory=list)


# ---------------------------------------------------------------- decoding

def _moov_first(data):
    """Move an MP4/M4A index in front of the audio so ffmpeg can read a pipe.

    Phones usually write the index last, which needs a seekable file. Doing the
    move in memory avoids saving the recording to disk.
    """
    atoms, pos = [], 0
    while pos + 8 <= len(data):
        size, kind = struct.unpack(">I4s", data[pos:pos + 8])
        if size == 1 and pos + 16 <= len(data):
            size = struct.unpack(">Q", data[pos + 8:pos + 16])[0]
        elif size == 0:
            size = len(data) - pos
        if size < 8:
            return data
        atoms.append((kind, data[pos:pos + size]))
        pos += size
    kinds = [k for k, _ in atoms]
    if b"moov" not in kinds or b"mdat" not in kinds or \
            kinds.index(b"moov") < kinds.index(b"mdat"):
        return data

    moov = bytearray(atoms[kinds.index(b"moov")][1])
    shift = len(moov)

    def patch(lo, hi):      # audio moves back by len(moov): fix chunk offsets
        while lo + 8 <= hi:
            size, kind = struct.unpack(">I4s", moov[lo:lo + 8])
            if size < 8:
                return
            if kind in (b"trak", b"mdia", b"minf", b"stbl"):
                patch(lo + 8, min(lo + size, hi))
            elif kind in (b"stco", b"co64"):
                fmt, width = (">I", 4) if kind == b"stco" else (">Q", 8)
                count = struct.unpack(">I", moov[lo + 12:lo + 16])[0]
                for i in range(count):
                    at = lo + 16 + i * width
                    value = struct.unpack(fmt, moov[at:at + width])[0] + shift
                    moov[at:at + width] = struct.pack(fmt, value)
            lo += size

    patch(8, len(moov))
    first_mdat = kinds.index(b"mdat")
    before = b"".join(a for k, a in atoms[:first_mdat])
    after = b"".join(a for k, a in atoms[first_mdat:] if k != b"moov")
    return before + bytes(moov) + after


def _ffmpeg_decode(data):
    if data[4:8] == b"ftyp":
        try:
            data = _moov_first(data)
        except struct.error:
            pass
    rate = 48000
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error",
           "-protocol_whitelist", "pipe", "-i", "pipe:0", "-t", str(MAX_READ),
           "-vn", "-ac", "1", "-ar", str(rate), "-f", "f32le", "pipe:1"]
    done = subprocess.run(cmd, input=data, capture_output=True, timeout=60,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return np.frombuffer(done.stdout[:len(done.stdout) // 4 * 4], "<f4"), rate


def decode(data):
    """Bytes of any supported file -> 8 kHz mono float array."""
    try:
        with sf.SoundFile(io.BytesIO(data)) as f:
            rate = f.samplerate
            x = f.read(int(MAX_READ * rate), always_2d=True).mean(axis=1)
    except (sf.LibsndfileError, RuntimeError, ValueError):
        try:
            x, rate = _ffmpeg_decode(data)
        except (OSError, subprocess.SubprocessError):
            x, rate = np.array([]), SR
    x = np.nan_to_num(np.asarray(x, dtype=np.float64))
    if len(x) == 0:
        raise AudioError(
            "This file could not be read as audio.",
            "It may be damaged, empty or not a sound file. Try exporting it "
            "again as WAV or MP3, or record directly in the browser.")
    if rate != SR:
        x = librosa.resample(x, orig_sr=rate, target_sr=SR)
    return x


# ----------------------------------------------------------- quality check

def _pitch(y):
    pitch = parselmouth.Sound(y, SR).to_pitch(0.01, F0_MIN, F0_MAX)
    return pitch.selected_array["frequency"], pitch.x1


def _is_speech(y, f0):
    spread = _spread(_tone_track(y))
    if spread > MAX_TONE_SPREAD:
        return True
    if spread < UNSURE_TONE_SPREAD or not (f0 > 0).any():
        return False
    semitones = 12 * np.log2(f0[f0 > 0])
    return np.median(np.abs(semitones - np.median(semitones))) > MAX_PITCH_MOVE


def _voiced(y):
    """Voiced or not, every 10 ms, plus the time of the first frame."""
    f0, t0 = _pitch(y)
    return f0 > 0, t0


def _tone_track(y):
    return librosa.feature.mfcc(y=y.astype(np.float32), sr=SR, n_mfcc=13,
                                n_fft=N_FFT, hop_length=HOP, n_mels=40)[1:]


def _spread(track):
    """How far the sound moves around: low for a held vowel, high for speech."""
    return float(np.sqrt((track.std(axis=1) ** 2).sum()))


def _hnr(y):
    v = parselmouth.Sound(y, SR).to_harmonicity_cc(0.01, F0_MIN, 0.1, 1.0).values
    v = v[v > -200]
    return float(v.mean()) if v.size else -200.0


def _snr(y):
    """Signal-to-noise estimate, using the notebook's between-harmonics floor."""
    P = np.abs(stft(y, fs=SR, nperseg=512, noverlap=448)[2]) ** 2
    floor = np.median(percentile_filter(P, 20, size=(13, 1)), axis=1).mean()
    noise = floor * _snr.calibration
    return float(10 * np.log10(max(P.mean() - noise, 1e-12) / (noise + 1e-12)))


def _calibrate():
    white = np.random.default_rng(0).standard_normal(SR * 20)
    P = np.abs(stft(white, fs=SR, nperseg=512, noverlap=448)[2]) ** 2
    return P.mean() / np.median(percentile_filter(P, 20, size=(13, 1)), axis=1).mean()


_snr.calibration = _calibrate()


def _steadiest(y, voiced, t0):
    """Start sample of the 3 s window with the most even, voiced sound."""
    track, n = _tone_track(y), int(WINDOW * SR)
    best = (np.inf, 0)
    for s in range(0, len(y) - n + 1, SR // 10):
        first = int(round((s / SR - t0) / 0.01))
        share = voiced[max(first, 0):first + int(WINDOW * 100)].mean()
        score = _spread(track[:, s // HOP:(s + n) // HOP]) * (1 + 3 * (1 - share))
        best = min(best, (score, s))
    return best[1]


def check(x, max_seconds):
    """Raise AudioError if unusable, else say which part to analyse."""
    peak = np.abs(x).max()
    if peak < SILENT_PEAK:
        raise AudioError(
            "The recording is silent.",
            "Check that the right microphone is selected and not muted, then "
            "record again about a hand's width from your mouth.")
    # Training recordings all peak at full scale, so match that.
    x = x / peak

    start, end = trim_bounds(x)
    if end - start < 0.3 * SR:
        raise AudioError(
            "There is almost no sound in this recording.",
            "Hold a steady \"ahhh\" for about 3 to 5 seconds and record again.")
    voiced, t0 = _voiced(x[start:end])
    voiced_seconds = voiced.sum() * 0.01 + 0.04   # Praat skips 40 ms at the edges

    if voiced_seconds < 0.5 and voiced.mean() < 0.3:
        raise AudioError(
            "No voice was found, only background noise.",
            "Move to a quiet room, hold the microphone closer and say a steady "
            "\"ahhh\" for about 3 to 5 seconds.")
    if _hnr(x[start:end]) > MAX_HNR:
        raise AudioError(
            "This sounds like an electronic tone, not a voice.",
            "Record a person saying a steady \"ahhh\", away from buzzing devices.")

    # Mostly unvoiced clip: keep the stretch between first and last voice.
    if voiced.mean() < MIN_VOICED_SHARE:
        at = np.flatnonzero(voiced)
        first = max(int((t0 + at[0] * 0.01 - 0.02) * SR), 0)
        last = int((t0 + at[-1] * 0.01 + 0.02) * SR)
        start, end = start + first, min(start + last, end)

    windowed = (end - start) / SR > max_seconds
    if windowed:
        voiced, t0 = _voiced(x[start:end])
        start += _steadiest(x[start:end], voiced, t0)
        end = start + int(WINDOW * SR)

    part = x[start:end]
    f0, _ = _pitch(part)
    voiced = f0 > 0
    kept = voiced.sum() * 0.01 + 0.04
    if len(part) >= SR and _is_speech(part, f0):
        raise AudioError(
            "This sounds like normal speech, not a steady \"ahhh\".",
            "Take a breath and hold one \"ahhh\" sound, without words or pauses, "
            "for about 3 to 5 seconds.")
    if kept < MIN_VOICE:
        raise AudioError(
            f"Only {int(kept * 10) / 10} s of clear voice was found. At least {MIN_VOICE} s is needed.",
            "Hold the \"ahhh\" for about 3 to 5 seconds in a quiet room, with "
            "the microphone close to your mouth.")
    if voiced.mean() < 0.5:
        raise AudioError(
            "The voice breaks up too much, or the background is too loud.",
            "Record one unbroken \"ahhh\" in a quiet room, closer to the microphone.")

    result = Checked(x, start, end, kept, _snr(part), windowed)
    if result.snr < NOISY_SNR:
        result.warnings.append(
            "The recording is noisy, which makes the result less reliable and "
            "can hide a Parkinson's-like pattern. Try a quieter room.")
    if windowed:
        result.warnings.append(
            "The clip was long, so only its steadiest 3 seconds were analysed. "
            "This tends to pull the score towards the healthy group. "
            "A 3 to 5 second recording avoids it.")
    if np.mean(np.abs(part) > 0.99) > 0.1:
        result.warnings.append(
            "The sound is distorted because it was too loud. "
            "Move a little further from the microphone.")
    return result
