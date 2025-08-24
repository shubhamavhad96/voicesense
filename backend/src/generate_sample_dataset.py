#!/usr/bin/env python3
"""
🎙️ VoiceSense: Sample Dataset Generator

This script generates sample audio files to test the feature extraction pipeline
when the actual RAVDESS dataset is not available.
"""

import os
import numpy as np
import soundfile as sf
from pathlib import Path


def generate_sample_audio(duration=3.0, sample_rate=22050, frequency=440):
    """
    Generate a simple sine wave audio sample.

    Args:
        duration (float): Audio duration in seconds
        sample_rate (int): Sample rate in Hz
        frequency (float): Frequency of sine wave in Hz

    Returns:
        tuple: (audio_data, sample_rate)
    """
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    audio = 0.3 * np.sin(2 * np.pi * frequency * t)
    return audio, sample_rate


def create_sample_dataset():
    """Create sample audio files with RAVDESS filename format."""
    print("🎙️ VoiceSense: Generating Sample Dataset")
    print("=" * 50)

    # Sample dataset structure
    sample_files = [
        # Actor_01 files
        ("Actor_01", "03-01-01-01-01-01-01.wav", "happy"),
        ("Actor_01", "03-01-02-01-01-01-01.wav", "calm"),
        ("Actor_01", "03-01-03-01-01-01-01.wav", "happy"),
        ("Actor_01", "03-01-04-01-01-01-01.wav", "sad"),
        ("Actor_01", "03-01-05-01-01-01-01.wav", "angry"),

        # Actor_02 files
        ("Actor_02", "03-01-01-01-01-01-02.wav", "happy"),
        ("Actor_02", "03-01-02-01-01-01-02.wav", "calm"),
        ("Actor_02", "03-01-06-01-01-01-02.wav", "fearful"),
        ("Actor_02", "03-01-07-01-01-01-02.wav", "disgust"),
        ("Actor_02", "03-01-08-01-01-01-02.wav", "surprised"),

        # Actor_03 files
        ("Actor_03", "03-01-01-01-01-01-03.wav", "happy"),
        ("Actor_03", "03-01-04-01-01-01-03.wav", "sad"),
        ("Actor_03", "03-01-05-01-01-01-03.wav", "angry"),
        ("Actor_03", "03-01-06-01-01-01-03.wav", "fearful"),
        ("Actor_03", "03-01-07-01-01-01-03.wav", "disgust"),
    ]

    data_dir = Path("../data/ravdess")

    print(f"📁 Creating sample dataset in: {data_dir}")
    print(f"🎯 Generating {len(sample_files)} sample audio files...")

    created_files = []

    for actor, filename, emotion in sample_files:
        # Create actor directory
        actor_dir = data_dir / actor
        actor_dir.mkdir(parents=True, exist_ok=True)

        # Generate audio file path
        file_path = actor_dir / filename

        # Generate different audio for different emotions
        if emotion == "happy":
            audio, sr = generate_sample_audio(frequency=880)  # Higher pitch
        elif emotion == "sad":
            audio, sr = generate_sample_audio(frequency=220)  # Lower pitch
        elif emotion == "angry":
            audio, sr = generate_sample_audio(
                frequency=660)  # Medium-high pitch
        elif emotion == "fearful":
            audio, sr = generate_sample_audio(frequency=330)  # Low pitch
        elif emotion == "disgust":
            audio, sr = generate_sample_audio(frequency=550)  # Medium pitch
        elif emotion == "surprised":
            audio, sr = generate_sample_audio(frequency=770)  # High pitch
        else:  # calm, neutral
            audio, sr = generate_sample_audio(frequency=440)  # Standard pitch

        # Save audio file
        sf.write(file_path, audio, sr)
        created_files.append((file_path, emotion))

        print(f"✅ Created: {actor}/{filename} ({emotion})")

    print(f"\n🎉 Sample dataset created successfully!")
    print(f"📊 Total files: {len(created_files)}")
    print(
        f"🎭 Emotions included: {', '.join(set([f[1] for f in created_files]))}")

    print(f"\n🔍 You can now test the feature extraction:")
    print(f"   cd src")
    print(f"   python test_label_parsing.py")
    print(f"   python prepare_dataset.py")

    return created_files


def main():
    """Main function."""
    try:
        created_files = create_sample_dataset()

        print("\n" + "=" * 50)
        print("🎯 Sample dataset ready for testing!")
        print("Run the feature extraction pipeline to test it out.")

    except Exception as e:
        print(f"❌ Error creating sample dataset: {e}")
        print("Make sure you have soundfile installed: pip install soundfile")


if __name__ == "__main__":
    main()
