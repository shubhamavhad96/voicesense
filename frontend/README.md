# 🎙️ VoiceSense Frontend

A beautiful Streamlit web interface for real-time speech emotion recognition.

## 🚀 Quick Start

### Option 1: Using the launcher script
```bash
./run_app.sh
```

### Option 2: Manual startup
```bash
cd frontend
streamlit run app.py
```

## 🌐 Access the App

Once running, open your browser and go to:
- **Local**: http://localhost:8501
- **Network**: http://your-ip:8501

## ✨ Features

- 🎤 **Real-time Recording**: Record audio directly from your microphone
- 📁 **File Upload**: Upload audio files (.wav, .mp3, .m4a, .flac)
- 🧠 **Instant Prediction**: Get emotion predictions in real-time
- 📊 **Audio Visualization**: View waveforms and MFCC features
- 🎨 **Beautiful UI**: Professional interface for demos and presentations
- 📱 **Responsive Design**: Works on desktop and mobile devices

## 🛠️ Requirements

- Python 3.8+
- Trained models in `../backend/models/`
- Microphone access for recording
- Modern web browser

## 🔧 Troubleshooting

### Microphone Issues
- Ensure microphone permissions are granted
- Check if microphone is working in other applications
- Try refreshing the browser page

### Model Loading Issues
- Ensure you've run the training script first
- Check that model files exist in `../backend/models/`
- Verify file permissions

## 📱 Usage Tips

1. **For Best Results**: Speak clearly and naturally
2. **Recording**: Wait for the countdown before speaking
3. **Environment**: Record in a quiet environment
4. **File Formats**: WAV files work best for analysis
5. **Demo Mode**: Use the upload feature to test with sample files

## 🎯 Perfect For

- **Job Interviews**: Showcase your AI/ML skills
- **Portfolio**: Professional project demonstration
- **Research**: Speech emotion recognition studies
- **Education**: Teaching machine learning concepts
- **Entertainment**: Fun emotion detection with friends
