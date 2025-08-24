#!/usr/bin/env python3
"""
🎙️ VoiceSense: Dataset Preparation Script

This script processes all audio files in the RAVDESS dataset:
1. Extracts emotion labels from filenames
2. Extracts MFCC features from audio files
3. Saves features and labels to CSV for model training
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from extract_features import extract_mfcc

# Configuration
DATA_DIR = "../data/ravdess"
OUTPUT_CSV = "../features/ravdess_features.csv"
FEATURES_DIR = "../features"

# Emotion label mapping from RAVDESS filename format
# Filename format: 03-01-01-01-01-01-01.wav
# Emotion is in the 3rd block (index 2)
LABEL_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}


def parse_emotion_label(filename):
    """
    Extract emotion label from RAVDESS filename.

    Args:
        filename (str): Audio filename (e.g., "03-01-01-01-01-01-01.wav")

    Returns:
        str: Emotion label or None if invalid
    """
    try:
        # Split filename by '-' and extract emotion code
        parts = filename.replace('.wav', '').split('-')
        if len(parts) >= 3:
            emotion_code = parts[2]
            return LABEL_MAP.get(emotion_code)
        return None
    except Exception as e:
        print(f"Error parsing filename {filename}: {e}")
        return None


def find_audio_files(data_dir):
    """
    Recursively find all .wav files in the dataset directory.

    Args:
        data_dir (str): Path to dataset directory

    Returns:
        list: List of audio file paths
    """
    audio_files = []
    data_path = Path(data_dir)

    if not data_path.exists():
        print(f"❌ Dataset directory not found: {data_dir}")
        return audio_files

    # Walk through all subdirectories
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if file.endswith('.wav'):
                file_path = os.path.join(root, file)
                audio_files.append(file_path)

    return audio_files


def extract_dataset_features(audio_files):
    """
    Extract features and labels from all audio files.

    Args:
        audio_files (list): List of audio file paths

    Returns:
        tuple: (features_list, labels_list, valid_files)
    """
    features_list = []
    labels_list = []
    valid_files = []

    print(f"🎯 Processing {len(audio_files)} audio files...")

    # Process each audio file with progress bar
    for file_path in tqdm(audio_files, desc="Extracting features"):
        try:
            # Extract emotion label from filename
            filename = os.path.basename(file_path)
            label = parse_emotion_label(filename)

            if label is None:
                print(f"⚠️  Skipping {filename}: Invalid emotion label")
                continue

            # Extract MFCC features
            features = extract_mfcc(file_path)

            if features is not None:
                features_list.append(features)
                labels_list.append(label)
                valid_files.append(file_path)
            else:
                print(f"⚠️  Skipping {filename}: Feature extraction failed")

        except Exception as e:
            print(f"❌ Error processing {file_path}: {e}")
            continue

    return features_list, labels_list, valid_files


def create_features_dataframe(features_list, labels_list):
    """
    Create a pandas DataFrame from features and labels.

    Args:
        features_list (list): List of feature arrays
        labels_list (list): List of emotion labels

    Returns:
        pd.DataFrame: DataFrame with features and labels
    """
    if not features_list:
        print("❌ No features extracted!")
        return None

    # Create feature columns (MFCC coefficients)
    feature_cols = [f"mfcc_{i}" for i in range(len(features_list[0]))]

    # Create DataFrame
    df = pd.DataFrame(features_list, columns=feature_cols)
    df['label'] = labels_list
    df['emotion_code'] = df['label'].map({v: k for k, v in LABEL_MAP.items()})

    return df


def save_features_csv(df, output_path):
    """
    Save features DataFrame to CSV file.

    Args:
        df (pd.DataFrame): Features DataFrame
        output_path (str): Output CSV file path
    """
    try:
        # Create features directory if it doesn't exist
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # Save to CSV
        df.to_csv(output_path, index=False)
        print(f"✅ Saved {len(df)} entries to {output_path}")

    except Exception as e:
        print(f"❌ Error saving CSV: {e}")


def print_dataset_statistics(df):
    """
    Print dataset statistics and class distribution.

    Args:
        df (pd.DataFrame): Features DataFrame
    """
    print("\n📊 Dataset Statistics")
    print("=" * 50)

    # Basic info
    print(f"Total samples: {len(df)}")
    # Exclude label and emotion_code
    print(f"Feature dimensions: {len(df.columns) - 2}")

    # Class distribution
    print(f"\n🎭 Emotion Class Distribution:")
    label_counts = df['label'].value_counts()
    for emotion, count in label_counts.items():
        percentage = (count / len(df)) * 100
        print(
            f"  {emotion.capitalize():<10}: {count:>4} samples ({percentage:>5.1f}%)")

    # Feature statistics
    feature_cols = [col for col in df.columns if col.startswith('mfcc_')]
    if feature_cols:
        print(f"\n🔢 Feature Statistics:")
        print(f"  MFCC coefficients: {len(feature_cols)}")
        print(
            f"  Feature range: {df[feature_cols].min().min():.4f} to {df[feature_cols].max().max():.4f}")
        print(f"  Feature mean: {df[feature_cols].mean().mean():.4f}")
        print(f"  Feature std: {df[feature_cols].std().mean():.4f}")


def main():
    """Main function to prepare the dataset."""
    print("🎙️ VoiceSense: Dataset Preparation")
    print("=" * 50)

    # Find all audio files
    print("🔍 Scanning for audio files...")
    audio_files = find_audio_files(DATA_DIR)

    if not audio_files:
        print("❌ No audio files found!")
        print(f"Please place RAVDESS dataset files in: {DATA_DIR}")
        return

    print(f"✅ Found {len(audio_files)} audio files")

    # Extract features and labels
    features_list, labels_list, valid_files = extract_dataset_features(
        audio_files)

    if not features_list:
        print("❌ No features extracted successfully!")
        return

    print(f"✅ Successfully processed {len(features_list)} files")

    # Create DataFrame
    print("📊 Creating features DataFrame...")
    df = create_features_dataframe(features_list, labels_list)

    if df is None:
        print("❌ Failed to create DataFrame!")
        return

    # Save to CSV
    print("💾 Saving features to CSV...")
    save_features_csv(df, OUTPUT_CSV)

    # Print statistics
    print_dataset_statistics(df)

    print("\n" + "=" * 50)
    print("🎯 Dataset preparation complete!")
    print("Ready for Day 3: Model training and evaluation")
    print(f"Features saved to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
