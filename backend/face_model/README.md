# Facial Emotion Recognition (FER) - Training

This module trains a CNN on the FER-2013 dataset to classify 7 emotions.

## Folder Structure
```
backend/face_model/
├── fer2013.csv            # Download from Kaggle and place here
├── trained_model.h5       # Output model (after training)
├── emotion_labels.json    # Label index → name mapping
└── train_face_model.py    # Training script
```

## Dataset
- Dataset: FER-2013
- Source: Kaggle (FER 2013)
- After download, place `fer2013.csv` in `backend/face_model/`

## Setup
Activate your Python environment with TensorFlow installed.
Example (re-using project venv):

```bash
cd /Users/shubhamavhad/Desktop/voicesense
source backend/venv/bin/activate
pip install -U tensorflow scikit-learn pandas numpy
```

Note: If TensorFlow is not available for your Python version, consider using Python 3.10 or 3.11 in a separate environment.

## Train
```bash
cd backend/face_model
python train_face_model.py
```

## Outputs
- `trained_model.h5`: Keras model for inference
- `emotion_labels.json`: Mapping from class index to label

## Next Steps
- Serve via API (Flask/FastAPI)
- Convert to TensorFlow.js or ONNX for frontend
- Add webcam demo for real-time FER
