#!/usr/bin/env python3
"""
🎙️ VoiceSense: Test Emotion Label Parsing

This script tests the emotion label extraction from RAVDESS filenames.
"""

from prepare_dataset import parse_emotion_label, LABEL_MAP


def test_label_parsing():
    """Test emotion label parsing with sample RAVDESS filenames."""
    print("🎙️ VoiceSense: Testing Emotion Label Parsing")
    print("=" * 50)

    # Test cases with expected RAVDESS filename format
    test_filenames = [
        "03-01-01-01-01-01-01.wav",  # Should be "happy"
        "03-01-02-01-01-01-01.wav",  # Should be "calm"
        "03-01-03-01-01-01-01.wav",  # Should be "happy"
        "03-01-04-01-01-01-01.wav",  # Should be "sad"
        "03-01-05-01-01-01-01.wav",  # Should be "angry"
        "03-01-06-01-01-01-01.wav",  # Should be "fearful"
        "03-01-07-01-01-01-01.wav",  # Should be "disgust"
        "03-01-08-01-01-01-01.wav",  # Should be "surprised"
        "03-01-01-01-01-01-01.wav",  # Should be "happy"
        "invalid_filename.wav",        # Should be None
        "03-01-09-01-01-01-01.wav",  # Should be None (invalid emotion code)
    ]

    print("📋 Label Mapping:")
    for code, emotion in LABEL_MAP.items():
        print(f"  {code} -> {emotion}")

    print(f"\n🧪 Testing {len(test_filenames)} filenames:")
    print("-" * 50)

    for i, filename in enumerate(test_filenames, 1):
        label = parse_emotion_label(filename)
        status = "✅" if label is not None else "❌"
        print(f"{status} Test {i:2d}: {filename:<30} -> {label or 'INVALID'}")

    print("\n" + "=" * 50)
    print("🎯 Label parsing test complete!")
    print("Ready to process actual RAVDESS dataset files")


if __name__ == "__main__":
    test_label_parsing()
