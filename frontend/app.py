#!/usr/bin/env python3
"""
🎙️ VoiceSense: Streamlit Web Interface

A beautiful web UI for real-time speech emotion recognition:
- Record audio from microphone
- Upload audio files
- Real-time emotion prediction
- Audio waveform visualization
- Professional interface for demos
"""

import streamlit as st
import sounddevice as sd
import numpy as np
import librosa
import matplotlib.pyplot as plt
import joblib
import os
import time
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="VoiceSense - Speech Emotion Recognition",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .emotion-result {
        font-size: 2rem;
        font-weight: bold;
        text-align: center;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .happy { background-color: #d4edda; color: #155724; border: 2px solid #c3e6cb; }
    .sad { background-color: #f8d7da; color: #721c24; border: 2px solid #f5c6cb; }
    .angry { background-color: #fff3cd; color: #856404; border: 2px solid #ffeaa7; }
    .neutral { background-color: #e2e3e5; color: #383d41; border: 2px solid #d6d8db; }
    .calm { background-color: #d1ecf1; color: #0c5460; border: 2px solid #bee5eb; }
    .fearful { background-color: #f8d7da; color: #721c24; border: 2px solid #f5c6cb; }
    .disgust { background-color: #d4edda; color: #155724; border: 2px solid #c3e6cb; }
    .surprised { background-color: #fff3cd; color: #856404; border: 2px solid #ffeaa7; }
    .upload-section {
        background-color: #f8f9fa;
        padding: 2rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .recording-section {
        background-color: #e8f5e8;
        padding: 2rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    """Load trained models and preprocessing components."""
    try:
        models_dir = Path("../backend/models")

        # Load SVM model
        model = joblib.load(models_dir / "svm_emotion_model.pkl")

        # Load label encoder
        encoder = joblib.load(models_dir / "label_encoder.pkl")

        # Load scaler
        scaler = joblib.load(models_dir / "scaler.pkl")

        return model, encoder, scaler

    except Exception as e:
        return None, None, None


def record_audio(duration=3, sample_rate=22050):
    """
    Record audio from microphone using sounddevice.

    Args:
        duration (int): Recording duration in seconds
        sample_rate (int): Sample rate in Hz

    Returns:
        numpy.ndarray: Recorded audio data
    """
    try:
        # Create a placeholder for recording status
        status_placeholder = st.empty()

        # Countdown
        for i in range(3, 0, -1):
            status_placeholder.info(f"🎤 Recording starts in {i}... Get ready!")
            time.sleep(1)

        status_placeholder.info("🎙️ Recording... Speak now!")

        # Record audio
        audio = sd.rec(int(duration * sample_rate),
                       samplerate=sample_rate, channels=1)
        sd.wait()

        status_placeholder.success("✅ Recording complete!")
        return audio.flatten()

    except Exception as e:
        st.error(f"❌ Recording error: {e}")
        return None


def extract_features(audio, sample_rate=22050, max_pad_len=174):
    """
    Extract MFCC features from audio data.

    Args:
        audio (numpy.ndarray): Audio data
        sample_rate (int): Sample rate
        max_pad_len (int): Maximum length for padding

    Returns:
        numpy.ndarray: Flattened MFCC features
    """
    try:
        # Validate input audio
        if audio is None or len(audio) == 0:
            st.error("❌ Invalid audio data received")
            return None

        # Extract MFCC features (40 coefficients)
        mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)

        # Pad or truncate to ensure consistent feature length
        pad_width = max_pad_len - mfcc.shape[1]
        if pad_width > 0:
            mfcc = np.pad(mfcc, pad_width=(
                (0, 0), (0, pad_width)), mode='constant')
        else:
            mfcc = mfcc[:, :max_pad_len]

        # Validate output features
        if mfcc.size == 0:
            st.error("❌ Feature extraction produced empty result")
            return None

        features = mfcc.flatten()
        st.success(f"✅ Features extracted successfully: {features.shape}")
        return features

    except Exception as e:
        st.error(f"❌ Feature extraction error: {e}")
        st.info("💡 Try recording again or check your microphone")
        return None


def predict_emotion(features, model, scaler, encoder):
    """
    Predict emotion from features using trained model.

    Args:
        features (numpy.ndarray): MFCC features
        model: Trained classifier
        scaler: Feature scaler
        encoder: Label encoder

    Returns:
        tuple: (emotion_label, confidence_score)
    """
    try:
        # Scale features
        features_scaled = scaler.transform([features])

        # Make prediction
        prediction = model.predict(features_scaled)
        emotion = encoder.inverse_transform(prediction)[0]

        # Get confidence if available
        confidence = None
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(features_scaled)
            confidence = np.max(proba) * 100

        return emotion, confidence

    except Exception as e:
        st.error(f"❌ Prediction error: {e}")
        return None, None


def plot_audio_waveform(audio, title="Audio Waveform"):
    """
    Create an interactive waveform plot using Plotly.

    Args:
        audio (numpy.ndarray): Audio data
        title (str): Plot title
    """
    try:
        # Create time axis
        sample_rate = 22050
        duration = len(audio) / sample_rate
        time_axis = np.linspace(0, duration, len(audio))

        # Create Plotly figure
        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=time_axis,
            y=audio,
            mode='lines',
            name='Audio Signal',
            line=dict(color='#1f77b4', width=2)
        ))

        fig.update_layout(
            title=title,
            xaxis_title="Time (seconds)",
            yaxis_title="Amplitude",
            height=400,
            showlegend=False,
            plot_bgcolor='white',
            paper_bgcolor='white'
        )

        fig.update_xaxes(gridcolor='lightgray', gridwidth=0.5)
        fig.update_yaxes(gridcolor='lightgray', gridwidth=0.5)

        st.plotly_chart(fig, use_container_width=True)

    except Exception as e:
        st.error(f"❌ Plotting error: {e}")


def plot_mfcc_features(mfcc_features, title="MFCC Features"):
    """
    Create an interactive MFCC spectrogram plot.

    Args:
        mfcc_features (numpy.ndarray): MFCC features
        title (str): Plot title
    """
    try:
        # Check if features exist
        if mfcc_features is None:
            st.error("❌ No MFCC features available for plotting")
            return

        # Reshape features back to 2D for visualization
        n_mfcc = 40
        max_len = 174
        mfcc_2d = mfcc_features.reshape(n_mfcc, -1)

        # Create Plotly heatmap
        fig = go.Figure(data=go.Heatmap(
            z=mfcc_2d,
            colorscale='Viridis'
        ))

        fig.update_layout(
            title=title,
            height=400,
            plot_bgcolor='white',
            paper_bgcolor='white',
            xaxis_title="Time Frames",
            yaxis_title="MFCC Coefficients"
        )

        st.plotly_chart(fig, use_container_width=True)

    except Exception as e:
        st.error(f"❌ MFCC plotting error: {e}")
        st.info("💡 This usually happens when audio processing fails")


def get_emotion_emoji(emotion):
    """Get emoji for emotion."""
    emoji_map = {
        "happy": "😊",
        "sad": "😢",
        "angry": "😠",
        "neutral": "😐",
        "calm": "😌",
        "fearful": "😨",
        "disgust": "🤢",
        "surprised": "😲"
    }
    return emoji_map.get(emotion.lower(), "🎭")


def display_emotion_result(emotion, confidence=None):
    """
    Display emotion prediction result with styling.

    Args:
        emotion (str): Predicted emotion
        confidence (float): Prediction confidence
    """
    emoji = get_emotion_emoji(emotion)

    # Create styled result display
    st.markdown(f"""
    <div class="emotion-result {emotion.lower()}">
        {emoji} Detected Emotion: <strong>{emotion.upper()}</strong>
        {f'<br>📊 Confidence: {confidence:.1f}%' if confidence else ''}
    </div>
    """, unsafe_allow_html=True)


def main():
    """Main Streamlit application."""

    # Header
    st.markdown('<h1 class="main-header">🎙️ VoiceSense</h1>',
                unsafe_allow_html=True)
    st.markdown('<h2 style="text-align: center; color: #666;">Speech Emotion Recognition System</h2>',
                unsafe_allow_html=True)

    # Sidebar
    st.sidebar.title("Settings")
    recording_duration = st.sidebar.slider(
        "Recording Duration (seconds)", 1, 10, 3)
    sample_rate = st.sidebar.selectbox("Sample Rate", [22050, 44100], index=0)

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Model Info")

    # Load models
    model, encoder, scaler = load_models()

    if model is None:
        st.error("❌ Cannot proceed without trained models!")
        st.info(
            "Please run the training script first: `python backend/src/train_model.py`")
        return

    # Show model status in sidebar
    st.sidebar.success("All models loaded successfully!")
    st.sidebar.info("SVM Classifier: Ready")
    st.sidebar.info("Label Encoder: Ready")
    st.sidebar.info("Feature Scaler: Ready")

    # Debug section
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Debug Info")

    if st.sidebar.button("Check System Status"):
        try:
            import sounddevice as sd
            st.sidebar.success("✅ Sounddevice working")
        except Exception as e:
            st.sidebar.error(f"❌ Sounddevice error: {e}")

        try:
            import librosa
            st.sidebar.success(f"✅ Librosa {librosa.__version__} working")
        except Exception as e:
            st.sidebar.error(f"❌ Librosa error: {e}")

        try:
            import plotly
            st.sidebar.success(f"✅ Plotly {plotly.__version__} working")
        except Exception as e:
            st.sidebar.error(f"❌ Plotly error: {e}")

        # Check model files
        models_dir = Path("../backend/models")
        if models_dir.exists():
            st.sidebar.success("✅ Models directory exists")
            model_files = list(models_dir.glob("*.pkl"))
            st.sidebar.info(f"📁 Found {len(model_files)} model files")
        else:
            st.sidebar.error("❌ Models directory not found")

    # Main content
    st.markdown("---")

    # Input method selection
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        input_method = st.radio(
            "Choose input method:",
            ["🎤 Record Voice", "📁 Upload Audio File"],
            horizontal=True
        )

    st.markdown("---")

    if input_method == "🎤 Record Voice":
        st.markdown('<div class="recording-section">', unsafe_allow_html=True)
        st.subheader("Voice Recording")
        st.write(
            "Click the button below to record your voice and detect emotions in real-time.")

        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if st.button("🎙️ Start Recording", type="primary", use_container_width=True):
                with st.spinner("🎤 Recording in progress..."):
                    audio = record_audio(recording_duration, sample_rate)

                if audio is not None:
                    # Extract features
                    with st.spinner("🧠 Processing audio..."):
                        features = extract_features(audio, sample_rate)

                    if features is not None:
                        # Make prediction
                        with st.spinner("🔮 Predicting emotion..."):
                            emotion, confidence = predict_emotion(
                                features, model, scaler, encoder)

                        if emotion:
                            # Display result
                            display_emotion_result(emotion, confidence)

                            # Show audio visualization
                            st.subheader("🎼 Audio Analysis")

                            col1, col2 = st.columns(2)
                            with col1:
                                plot_audio_waveform(audio, "Audio Waveform")

                            with col2:
                                if features is not None:
                                    plot_mfcc_features(
                                        features, "MFCC Features")
                                else:
                                    st.error(
                                        "❌ Cannot display MFCC features - extraction failed")

                            # Additional info
                            st.info(
                                f"📊 Audio Details: {len(audio)} samples, {recording_duration}s duration, {sample_rate} Hz sample rate")
                    else:
                        st.error(
                            "❌ Feature extraction failed. Please try recording again.")
                else:
                    st.error(
                        "❌ Audio recording failed. Please check your microphone and try again.")

        st.markdown('</div>', unsafe_allow_html=True)

    elif input_method == "📁 Upload Audio File":
        st.markdown('<div class="upload-section">', unsafe_allow_html=True)
        st.subheader("📁 Audio File Upload")
        st.write(
            "Upload an audio file (.wav, .mp3, .m4a) to analyze emotions in pre-recorded speech.")

        uploaded_file = st.file_uploader(
            "Choose an audio file",
            type=['wav', 'mp3', 'm4a', 'flac'],
            help="Supported formats: WAV, MP3, M4A, FLAC"
        )

        if uploaded_file is not None:
            st.success(f"✅ File uploaded: {uploaded_file.name}")

            try:
                # Load audio file
                with st.spinner("📁 Loading audio file..."):
                    audio, file_sr = librosa.load(
                        uploaded_file, sr=sample_rate)

                # Extract features
                with st.spinner("🧠 Processing audio..."):
                    features = extract_features(audio, sample_rate)

                if features is not None:
                    # Make prediction
                    with st.spinner("🔮 Predicting emotion..."):
                        emotion, confidence = predict_emotion(
                            features, model, scaler, encoder)

                    if emotion:
                        # Display result
                        display_emotion_result(emotion, confidence)

                        # Show audio visualization
                        st.subheader("🎼 Audio Analysis")

                        col1, col2 = st.columns(2)
                        with col1:
                            plot_audio_waveform(
                                audio, f"Audio Waveform - {uploaded_file.name}")

                        with col2:
                            if features is not None:
                                plot_mfcc_features(features, "MFCC Features")
                            else:
                                st.error(
                                    "❌ Cannot display MFCC features - extraction failed")

                        # File info
                        st.info(
                            f"📁 File: {uploaded_file.name} | Duration: {len(audio)/sample_rate:.2f}s | Sample Rate: {sample_rate} Hz")
                else:
                    st.error(
                        "❌ Feature extraction failed. Please try with a different audio file.")

            except Exception as e:
                st.error(f"❌ Error processing file: {e}")

        st.markdown('</div>', unsafe_allow_html=True)

    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 1rem;">
        🎙️ VoiceSense - Built by Shubham<br>
        Real-time Speech Emotion Recognition powered by Machine Learning
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
