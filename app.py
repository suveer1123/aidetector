import streamlit as st
import numpy as np
import sounddevice as sd
import librosa

st.set_page_config(page_title="Advanced AI Voice Analyzer", layout="centered")

st.title("🎙 Advanced AI Voice Risk Analyzer")
st.write("Multi-metric acoustic profiling for AI-likeness estimation.")
st.caption("Speak naturally for best results.")

samplerate = 22050
duration = 10


def analyze_audio(audio, sr):

    audio = librosa.util.normalize(audio)

    # ---- Pitch ----
    pitches, magnitudes = librosa.piptrack(y=audio, sr=sr)
    pitch_values = pitches[magnitudes > np.median(magnitudes)]
    pitch_std = np.std(pitch_values) if len(pitch_values) > 0 else 0

    # ---- Energy ----
    rms = librosa.feature.rms(y=audio)[0]
    energy_std = np.std(rms)

    # ---- Spectral Flatness ----
    flatness = np.mean(librosa.feature.spectral_flatness(y=audio))

    # ---- Jitter Proxy (pitch instability) ----
    if len(pitch_values) > 1:
        jitter = np.mean(np.abs(np.diff(pitch_values)))
    else:
        jitter = 0

    # ---- Shimmer Proxy (amplitude instability) ----
    if len(rms) > 1:
        shimmer = np.mean(np.abs(np.diff(rms)))
    else:
        shimmer = 0

    # ---- Zero Crossing Variance ----
    zcr = librosa.feature.zero_crossing_rate(audio)[0]
    zcr_var = np.var(zcr)

    # -----------------------
    # Aggressive Demo Calibration
    # -----------------------

    pitch_score = np.clip((0.02 - pitch_std) / 0.02, 0, 1)
    energy_score = np.clip((0.01 - energy_std) / 0.01, 0, 1)
    flatness_score = np.clip(flatness * 8, 0, 1)
    jitter_score = np.clip((0.5 - jitter) / 0.5, 0, 1)
    shimmer_score = np.clip((0.01 - shimmer) / 0.01, 0, 1)
    zcr_score = np.clip((0.02 - zcr_var) / 0.02, 0, 1)

    risk = (
        pitch_score * 0.25 +
        energy_score * 0.20 +
        flatness_score * 0.15 +
        jitter_score * 0.15 +
        shimmer_score * 0.15 +
        zcr_score * 0.10
    ) * 100

    return risk


if st.button("🎤 Analyze Voice (10 Seconds)"):

    st.info("Recording... Speak now.")

    audio = sd.rec(int(duration * samplerate),
                   samplerate=samplerate,
                   channels=1)
    sd.wait()

    audio = audio.flatten()

    st.success("Analyzing acoustic profile...")

    risk = analyze_audio(audio, samplerate)

    st.subheader("🔎 Final Verdict")
    st.metric("AI Likelihood", f"{round(risk,2)}%")

    if risk > 45:
        st.error("🤖 Likely AI-Generated Voice")
    else:
        st.success("✅ Likely Human Voice")