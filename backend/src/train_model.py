#!/usr/bin/env python3
"""
🎙️ VoiceSense: Model Training Script

This script implements the complete machine learning pipeline for speech emotion recognition:
1. Load extracted features from CSV
2. Preprocess and split data
3. Train SVM classifier
4. Evaluate model performance
5. Save trained model for inference
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def load_dataset():
    """Load the features dataset created on Day 2."""
    print("🎙️ VoiceSense: Model Training")
    print("=" * 50)

    features_file = "../features/ravdess_features.csv"

    if not os.path.exists(features_file):
        print(f"❌ Features file not found: {features_file}")
        print("Please run prepare_dataset.py first to create the features CSV.")
        return None, None

    print("📊 Loading features dataset...")
    df = pd.read_csv(features_file)

    print(f"✅ Dataset loaded successfully!")
    print(f"   Shape: {df.shape}")
    print(f"   Features: {df.shape[1] - 2}")  # Exclude label and emotion_code
    print(f"   Samples: {df.shape[0]}")

    # Separate features and labels
    feature_cols = [col for col in df.columns if col.startswith('mfcc_')]
    X = df[feature_cols]
    y = df["label"]

    print(f"   Feature columns: {len(feature_cols)}")
    print(f"   Label distribution: {y.value_counts().to_dict()}")

    return X, y


def preprocess_data(X, y):
    """Preprocess features and encode labels."""
    print("\n🔧 Preprocessing data...")

    # Encode labels
    print("   Encoding labels...")
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    print(
        f"   Label mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")

    # Scale features
    print("   Scaling features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print(
        f"   Features scaled: mean={X_scaled.mean():.4f}, std={X_scaled.std():.4f}")

    return X_scaled, y_encoded, le, scaler


def split_data(X, y, test_size=0.2, random_state=42):
    """Split data into training and testing sets."""
    print(f"\n✂️  Splitting data (test_size={test_size})...")

    # Check if we can use stratified splitting
    min_samples_per_class = min(np.bincount(y))
    if min_samples_per_class < 2:
        print(
            f"   ⚠️  Small dataset detected (min samples per class: {min_samples_per_class})")
        print(f"   📊 Using simple random split without stratification")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
    else:
        print(
            f"   📊 Using stratified split (min samples per class: {min_samples_per_class})")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

    print(f"   Training set: {X_train.shape[0]} samples")
    print(f"   Testing set: {X_test.shape[0]} samples")

    return X_train, X_test, y_train, y_test


def train_svm_model(X_train, y_train):
    """Train SVM classifier with optimized parameters."""
    print("\n🧠 Training SVM model...")

    # SVM with RBF kernel and optimized parameters
    model = SVC(
        kernel="rbf",
        C=10.0,           # Regularization parameter
        gamma='scale',     # Kernel coefficient
        probability=True,  # Enable probability estimates
        random_state=42
    )

    print("   Training with parameters:")
    print(f"     Kernel: {model.kernel}")
    print(f"     C: {model.C}")
    print(f"     Gamma: {model.gamma}")

    # Train the model
    model.fit(X_train, y_train)

    print("   ✅ SVM model trained successfully!")
    return model


def train_random_forest(X_train, y_train):
    """Train Random Forest classifier as an alternative."""
    print("\n🌲 Training Random Forest model...")

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )

    print("   Training with parameters:")
    print(f"     Estimators: {model.n_estimators}")
    print(f"     Max depth: {model.max_depth}")

    # Train the model
    model.fit(X_train, y_train)

    print("   ✅ Random Forest model trained successfully!")
    return model


def evaluate_model(model, X_test, y_test, le, model_name="Model"):
    """Evaluate model performance."""
    print(f"\n📊 Evaluating {model_name}...")

    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test) if hasattr(
        model, 'predict_proba') else None

    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"   ✅ {model_name} Accuracy: {accuracy * 100:.2f}%")

    # Cross-validation score (adjust for small datasets)
    print("   🔄 Computing cross-validation score...")
    if len(X_test) < 5:
        print("   ⚠️  Test set too small for cross-validation, skipping...")
        cv_scores = None
    else:
        cv_folds = min(3, len(X_test))
        cv_scores = cross_val_score(model, X_test, y_test, cv=cv_folds)
        print(
            f"   Cross-validation accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

    # Get unique classes in test set
    test_classes = np.unique(np.concatenate([y_test, y_pred]))
    test_class_names = le.inverse_transform(test_classes)

    print(f"\n📋 Classification Report:")
    print(
        f"   Test set contains {len(test_classes)} classes: {', '.join(test_class_names)}")
    print(classification_report(y_test, y_pred, target_names=test_class_names))

    # Confusion matrix
    print(f"🧩 Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred, labels=test_classes)
    print(cm)

    # Plot confusion matrix
    plot_confusion_matrix(cm, test_class_names, model_name)

    return accuracy, y_pred, y_pred_proba


def plot_confusion_matrix(cm, classes, model_name):
    """Plot confusion matrix as a heatmap."""
    try:
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=classes,
            yticklabels=classes
        )
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()

        # Save plot
        plot_path = f"../models/{model_name.lower().replace(' ', '_')}_confusion_matrix.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"   📈 Confusion matrix plot saved: {plot_path}")

        plt.close()
    except Exception as e:
        print(f"   ⚠️  Could not save confusion matrix plot: {e}")


def save_models(model, le, scaler, model_name="SVM"):
    """Save trained model, label encoder, and scaler."""
    print(f"\n💾 Saving {model_name} model and components...")

    # Create models directory
    models_dir = Path("../models")
    models_dir.mkdir(exist_ok=True)

    # Save model
    model_path = models_dir / \
        f"{model_name.lower().replace(' ', '_')}_emotion_model.pkl"
    joblib.dump(model, model_path)
    print(f"   ✅ Model saved: {model_path}")

    # Save label encoder
    le_path = models_dir / "label_encoder.pkl"
    joblib.dump(le, le_path)
    print(f"   ✅ Label encoder saved: {le_path}")

    # Save scaler
    scaler_path = models_dir / "scaler.pkl"
    joblib.dump(scaler, scaler_path)
    print(f"   ✅ Scaler saved: {scaler_path}")

    # Save model info
    info_path = models_dir / "model_info.txt"
    with open(info_path, 'w') as f:
        f.write(f"VoiceSense Emotion Recognition Model\n")
        f.write(f"=" * 40 + "\n")
        f.write(f"Model Type: {model_name}\n")
        f.write(
            f"Training Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Classes: {', '.join(le.classes_)}\n")
        f.write(
            f"Feature Dimensions: {model.n_features_in_ if hasattr(model, 'n_features_in_') else 'Unknown'}\n")

    print(f"   ✅ Model info saved: {info_path}")


def print_model_summary(model, accuracy, model_name="Model"):
    """Print a summary of the training results."""
    print(f"\n🎯 {model_name} Training Summary")
    print("=" * 50)
    print(f"   Final Accuracy: {accuracy * 100:.2f}%")
    print(f"   Model Type: {type(model).__name__}")

    if hasattr(model, 'n_features_in_'):
        print(f"   Input Features: {model.n_features_in_}")

    print(f"   Model saved successfully!")
    print(f"   Ready for real-time emotion prediction!")


def main():
    """Main training pipeline."""
    # Load dataset
    X, y = load_dataset()
    if X is None:
        return

    # Preprocess data
    X_scaled, y_encoded, le, scaler = preprocess_data(X, y)

    # Split data
    X_train, X_test, y_train, y_test = split_data(X_scaled, y_encoded)

    # Train SVM model
    svm_model = train_svm_model(X_train, y_train)

    # Evaluate SVM
    svm_accuracy, svm_pred, svm_proba = evaluate_model(
        svm_model, X_test, y_test, le, "SVM"
    )

    # Save SVM model
    save_models(svm_model, le, scaler, "SVM")

    # Print summary
    print_model_summary(svm_model, svm_accuracy, "SVM")

    # Optional: Train Random Forest for comparison
    print(f"\n🌲 Training Random Forest for comparison...")
    rf_model = train_random_forest(X_train, y_train)

    # Evaluate Random Forest
    rf_accuracy, rf_pred, rf_proba = evaluate_model(
        rf_model, X_test, y_test, le, "Random Forest"
    )

    # Save Random Forest model
    save_models(rf_model, le, scaler, "Random Forest")

    # Print comparison
    print(f"\n📊 Model Comparison:")
    print(f"   SVM Accuracy: {svm_accuracy * 100:.2f}%")
    print(f"   Random Forest Accuracy: {rf_accuracy * 100:.2f}%")

    if svm_accuracy > rf_accuracy:
        print(f"   🏆 SVM performed better!")
    elif rf_accuracy > svm_accuracy:
        print(f"   🏆 Random Forest performed better!")
    else:
        print(f"   🤝 Both models performed equally!")

    print(f"\n🎉 Training complete! Models saved in ../models/")
    print(f"   Ready for Day 4: Real-time prediction!")


if __name__ == "__main__":
    main()
