import librosa
import numpy as np


def extract_mfcc(file_path, max_pad_len=174):
    """
    Extract MFCC features from an audio file.

    Args:
        file_path (str): Path to the audio file
        max_pad_len (int): Maximum length for padding/truncating MFCC features

    Returns:
        numpy.ndarray: Flattened MFCC features or None if error occurs
    """
    try:
        # Load audio file with librosa
        audio, sample_rate = librosa.load(file_path, res_type='kaiser_fast')

        # Extract MFCC features (40 coefficients)
        mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)

        # Pad or truncate to ensure consistent feature length
        pad_width = max_pad_len - mfcc.shape[1]
        if pad_width > 0:
            # Pad with zeros if shorter than max_pad_len
            mfcc = np.pad(mfcc, pad_width=(
                (0, 0), (0, pad_width)), mode='constant')
        else:
            # Truncate if longer than max_pad_len
            mfcc = mfcc[:, :max_pad_len]

        # Flatten the 2D MFCC array to 1D
        return mfcc.flatten()

    except Exception as e:
        print(f"Error encountered while parsing file: {file_path}")
        print(f"Error details: {str(e)}")
        return None


def extract_multiple_features(file_paths, max_pad_len=174):
    """
    Extract MFCC features from multiple audio files.

    Args:
        file_paths (list): List of audio file paths
        max_pad_len (int): Maximum length for padding/truncating MFCC features

    Returns:
        tuple: (features_list, valid_paths) where features_list contains extracted features
               and valid_paths contains paths of successfully processed files
    """
    features_list = []
    valid_paths = []

    for file_path in file_paths:
        features = extract_mfcc(file_path, max_pad_len)
        if features is not None:
            features_list.append(features)
            valid_paths.append(file_path)

    return features_list, valid_paths
