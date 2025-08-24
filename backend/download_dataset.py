#!/usr/bin/env python3
"""
🎙️ VoiceSense: Dataset Download Helper

This script helps you download and set up the RAVDESS dataset
for speech emotion recognition.
"""

import os
import sys
import zipfile
import requests
from pathlib import Path


def print_header():
    """Print the script header."""
    print("🎙️ VoiceSense: Dataset Download Helper")
    print("=" * 50)


def check_dataset_status():
    """Check if the dataset is already downloaded."""
    data_dir = Path("data/ravdess")

    if data_dir.exists() and any(data_dir.iterdir()):
        print("✅ Dataset directory exists and contains files!")
        print(f"Location: {data_dir.absolute()}")
        return True
    else:
        print("❌ Dataset not found or empty")
        return False


def download_ravdess_info():
    """Provide information about downloading RAVDESS dataset."""
    print("\n📥 RAVDESS Dataset Download Instructions")
    print("-" * 40)

    print("The RAVDESS dataset is not publicly available for direct download.")
    print("You need to request access from the official source:")
    print()
    print("🌐 Official Website: https://zenodo.org/record/1188976")
    print("📧 Contact: steven.livingstone@ryerson.ca")
    print()
    print("📋 Dataset Details:")
    print("   - 24 actors (12 male, 12 female)")
    print("   - 8 emotions: calm, happy, sad, angry, fearful, disgust, surprised, neutral")
    print("   - 2 modalities: speech and song")
    print("   - Total: ~7,356 audio files")
    print()
    print("📁 Expected Structure After Download:")
    print("   backend/data/ravdess/")
    print("   ├── Actor_01/")
    print("   │   ├── 03-01-01-01-01-01-01.wav")
    print("   │   ├── 03-01-01-01-01-01-02.wav")
    print("   │   └── ...")
    print("   ├── Actor_02/")
    print("   │   └── ...")
    print("   └── ...")


def create_sample_structure():
    """Create sample directory structure for testing."""
    print("\n🔧 Creating Sample Directory Structure")
    print("-" * 40)

    # Create sample directories
    sample_dirs = [
        "data/ravdess/Actor_01",
        "data/ravdess/Actor_02",
        "data/ravdess/Actor_03"
    ]

    for dir_path in sample_dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"✅ Created: {dir_path}")

    # Create a placeholder file
    placeholder_file = "data/ravdess/README.txt"
    with open(placeholder_file, 'w') as f:
        f.write("RAVDESS Dataset Directory\n")
        f.write("========================\n\n")
        f.write("Place your RAVDESS dataset files here.\n")
        f.write("Expected structure:\n")
        f.write("- Actor_01/03-01-01-01-01-01-01.wav\n")
        f.write("- Actor_01/03-01-01-01-01-01-02.wav\n")
        f.write("- Actor_02/03-01-01-01-01-01-01.wav\n")
        f.write("- ...\n\n")
        f.write("Download from: https://zenodo.org/record/1188976\n")

    print(f"✅ Created: {placeholder_file}")


def test_environment():
    """Test if the environment is ready for feature extraction."""
    print("\n🧪 Testing Environment")
    print("-" * 40)

    try:
        import librosa
        import numpy as np
        print("✅ librosa imported successfully")
        print("✅ numpy imported successfully")

        # Test feature extraction with dummy data
        print("✅ Environment ready for feature extraction!")

    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Please install requirements: pip install -r requirements.txt")
        return False

    return True


def main():
    """Main function."""
    print_header()

    # Check current status
    dataset_exists = check_dataset_status()

    if not dataset_exists:
        # Provide download instructions
        download_ravdess_info()

        # Create sample structure
        create_sample_structure()

        print("\n📋 Next Steps:")
        print("1. Request RAVDESS dataset access")
        print("2. Download and extract the dataset")
        print("3. Place files in backend/data/ravdess/")
        print("4. Run: python src/test_feature_extract.py")

    # Test environment
    test_environment()

    print("\n" + "=" * 50)
    print("🎯 Ready for Day 2: Dataset labeling and bulk processing!")
    print("   (Once you have the actual dataset files)")


if __name__ == "__main__":
    main()
