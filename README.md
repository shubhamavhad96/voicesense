# VoiceSense 🎙️

**Real-time Speech & Facial Emotion Recognition powered by Machine Learning**

VoiceSense is a comprehensive emotion recognition system that combines speech emotion recognition (SER) and facial emotion recognition (FER) using traditional machine learning and deep learning approaches.

## 🚀 Features

### Speech Emotion Recognition (SER)
- **Real-time microphone recording** with instant emotion detection
- **Audio file upload** support for batch processing
- **MFCC feature extraction** using librosa
- **Multiple ML models**: SVM and Random Forest classifiers
- **Interactive web interface** built with Streamlit
- **Audio visualization** with waveform and MFCC plots

### Facial Emotion Recognition (FER)
- **CNN-based deep learning model** for facial expression classification
- **FER-2013 dataset** training support
- **7 emotion classes**: Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral
- **Real-time camera integration** (coming soon)

## 🏗️ Project Structure

```
voicesense/
├── backend/                 # Core ML backend
│   ├── src/                # Source code
│   │   ├── extract_features.py      # MFCC feature extraction
│   │   ├── prepare_dataset.py       # Dataset preparation
│   │   ├── train_model.py          # ML model training
│   │   └── ...
│   ├── face_model/         # Facial emotion recognition
│   │   ├── train_face_model.py     # CNN training script
│   │   └── requirements.txt         # FER dependencies
│   ├── models/             # Trained models storage
│   └── data/               # Dataset storage
├── frontend/               # Streamlit web interface
│   ├── app.py             # Main Streamlit application
│   ├── requirements.txt   # Frontend dependencies
│   └── run_app.sh        # App launcher script
└── README.md              # This file
```

## 🛠️ Installation

### Prerequisites
- Python 3.8+ (3.11 recommended for TensorFlow)
- pip package manager

### Backend Setup
```bash
cd backend
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Frontend Setup
```bash
cd frontend
pip install -r requirements.txt
```

### Facial Model Setup
```bash
cd backend/face_model
python -m venv venv_tf
source venv_tf/bin/activate
pip install -r requirements.txt
```

## 📊 Dataset Requirements

### Speech Emotion Recognition
- **RAVDESS Dataset**: Download from [RAVDESS official site](https://zenodo.org/record/1188976)
- Place audio files in `backend/data/ravdess/` directory
- Run `python backend/src/prepare_dataset.py` to extract features

### Facial Emotion Recognition
- **FER-2013 Dataset**: Download from [Kaggle](https://www.kaggle.com/datasets/msambare/fer2013)
- Place `fer2013.csv` in `backend/face_model/` directory
- Run `python backend/face_model/train_face_model.py` to train the CNN

## 🚀 Usage

### Speech Emotion Recognition
1. **Train the model**:
   ```bash
   cd backend
   source venv/bin/activate
   python src/train_model.py
   ```

2. **Run the web interface**:
   ```bash
   cd frontend
   streamlit run app.py
   ```

3. **Real-time CLI prediction**:
   ```bash
   cd backend
   source venv/bin/activate
   python src/realtime_predict.py
   ```

### Facial Emotion Recognition
1. **Train the CNN model**:
   ```bash
   cd backend/face_model
   source venv_tf/bin/activate
   python train_face_model.py
   ```

## 🎯 Model Performance

### Speech Emotion Recognition
- **SVM Classifier**: Optimized with RBF kernel
- **Random Forest**: Ensemble method for robust predictions
- **Feature Engineering**: 40 MFCC coefficients with padding
- **Evaluation Metrics**: Accuracy, Classification Report, Confusion Matrix

### Facial Emotion Recognition
- **CNN Architecture**: Convolutional layers with dropout
- **Data Augmentation**: Real-time augmentation during training
- **Optimization**: Adam optimizer with categorical crossentropy loss
- **Performance**: Trained on FER-2013 dataset with 7 emotion classes

## 🔧 Configuration

### Audio Settings
- **Sample Rate**: 22050 Hz (librosa default)
- **MFCC Features**: 40 coefficients
- **Max Padding Length**: 174 frames
- **Audio Format**: WAV, MP3, FLAC, M4A

### Model Parameters
- **SVM Kernel**: RBF with automatic gamma scaling
- **Random Forest**: 100 estimators with max_depth optimization
- **CNN**: Configurable layers and dropout rates

## 📱 Web Interface Features

- **Real-time Recording**: Microphone input with instant emotion detection
- **File Upload**: Support for various audio formats
- **Visualization**: Waveform plots and MFCC heatmaps
- **Model Information**: Display of loaded models and system status
- **Responsive Design**: Mobile-friendly interface

## 🐛 Troubleshooting

### Common Issues
1. **Model Loading Errors**: Ensure models are trained and saved in `backend/models/`
2. **Audio Recording Issues**: Check microphone permissions and system audio settings
3. **TensorFlow Errors**: Use Python 3.11 for optimal compatibility
4. **Dataset Issues**: Verify dataset paths and file formats

### Debug Tools
- **System Status Check**: Available in the web interface sidebar
- **Error Logging**: Comprehensive error handling with user feedback
- **Validation**: Input validation for audio files and recording

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👨‍💻 Author

**Shubham Avhad**

Built with ❤️ using Streamlit, Librosa, Scikit-learn, and TensorFlow.

## 🙏 Acknowledgments

- **RAVDESS Dataset**: For speech emotion recognition training data
- **FER-2013 Dataset**: For facial expression recognition training data
- **Open Source Libraries**: Librosa, Scikit-learn, TensorFlow, Streamlit

---

**VoiceSense** - Making emotion recognition accessible and real-time! 🎭🎵
