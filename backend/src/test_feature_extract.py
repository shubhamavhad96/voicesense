from extract_features import extract_mfcc
import os


def test_feature_extraction():
    """
    Test the MFCC feature extraction on a sample audio file.
    This script will be used to verify the feature extraction works correctly.
    """
    print("🎙️ VoiceSense: Testing Feature Extraction")
    print("=" * 50)

    # Sample test file path (RAVDESS format)
    test_file = "../data/ravdess/Actor_01/03-01-01-01-01-01-01.wav"

    print(f"Testing file: {test_file}")
    print(f"File exists: {os.path.exists(test_file)}")

    if os.path.exists(test_file):
        print("✅ Test file found! Extracting features...")

        # Extract features
        features = extract_mfcc(test_file)

        if features is not None:
            print(f"✅ Feature extraction successful!")
            print(f"Feature shape: {features.shape}")
            print(f"Feature type: {type(features)}")
            print(f"Feature dtype: {features.dtype}")
            print(f"First 10 values: {features[:10]}")
            print(f"Last 10 values: {features[-10:]}")
        else:
            print("❌ Feature extraction failed!")
    else:
        print("❌ Test file not found!")
        print("Please download the RAVDESS dataset and place it in backend/data/ravdess/")
        print("Expected path: backend/data/ravdess/Actor_01/03-01-01-01-01-01-01.wav")


if __name__ == "__main__":
    test_feature_extraction()
