"""
🎙️ VoiceSense: Feature Extraction Demo

This script demonstrates how to use the feature extraction functions
for speech emotion recognition.
"""

import numpy as np
from extract_features import extract_mfcc, extract_multiple_features
import os


def demo_single_file():
    """Demonstrate feature extraction from a single file."""
    print("🎯 Demo: Single File Feature Extraction")
    print("-" * 40)

    # Example file path (you would replace this with actual audio file)
    sample_file = "../data/ravdess/Actor_01/03-01-01-01-01-01-01.wav"

    print(f"File: {sample_file}")

    if os.path.exists(sample_file):
        features = extract_mfcc(sample_file)
        if features is not None:
            print(f"✅ Success! Features shape: {features.shape}")
            print(f"Feature vector length: {len(features)}")
            print(f"Data type: {features.dtype}")
            print(f"Sample values: {features[:5]}...")
        else:
            print("❌ Feature extraction failed")
    else:
        print("⚠️  File not found - this is expected without the dataset")
        print("   Download RAVDESS dataset to test with real audio files")


def demo_multiple_files():
    """Demonstrate feature extraction from multiple files."""
    print("\n🎯 Demo: Multiple Files Feature Extraction")
    print("-" * 40)

    # Example file paths (you would replace these with actual audio files)
    sample_files = [
        "../data/ravdess/Actor_01/03-01-01-01-01-01-01.wav",
        "../data/ravdess/Actor_01/03-01-01-01-01-01-02.wav",
        "../data/ravdess/Actor_02/03-01-01-01-01-01-01.wav"
    ]

    print(f"Files to process: {len(sample_files)}")

    # Check which files exist
    existing_files = [f for f in sample_files if os.path.exists(f)]
    print(f"Existing files: {len(existing_files)}")

    if existing_files:
        features_list, valid_paths = extract_multiple_features(existing_files)
        print(f"✅ Successfully processed: {len(features_list)} files")

        for i, (features, path) in enumerate(zip(features_list, valid_paths)):
            print(
                f"  File {i+1}: {os.path.basename(path)} -> Shape: {features.shape}")
    else:
        print("⚠️  No files found - this is expected without the dataset")
        print("   Download RAVDESS dataset to test with real audio files")


def demo_feature_analysis():
    """Demonstrate feature analysis and statistics."""
    print("\n🎯 Demo: Feature Analysis")
    print("-" * 40)

    # Create dummy features for demonstration
    print("Creating dummy features for demonstration...")
    dummy_features = np.random.randn(6960)  # Same shape as real MFCC features

    print(f"Dummy features shape: {dummy_features.shape}")
    print(f"Mean: {dummy_features.mean():.4f}")
    print(f"Std: {dummy_features.std():.4f}")
    print(f"Min: {dummy_features.min():.4f}")
    print(f"Max: {dummy_features.max():.4f}")

    # Show how features would be used in ML
    print(f"\nML Model Input Shape: {dummy_features.reshape(1, -1).shape}")
    print("Ready for: sklearn, tensorflow, pytorch, etc.")


def main():
    """Run all demos."""
    print("🎙️ VoiceSense: Feature Extraction Demo")
    print("=" * 50)

    demo_single_file()
    demo_multiple_files()
    demo_feature_analysis()

    print("\n" + "=" * 50)
    print("🎯 Next Steps:")
    print("1. Download RAVDESS dataset")
    print("2. Place audio files in backend/data/ravdess/")
    print("3. Run test_feature_extract.py with real data")
    print("4. Proceed to Day 2: Dataset labeling and bulk processing")


if __name__ == "__main__":
    main()
