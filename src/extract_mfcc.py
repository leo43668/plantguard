# Convert audio files into MFCC features
import os
import numpy as np
import pandas as pd
import librosa
from tqdm import tqdm

# Input and output paths
CSV_PATH = r"C:\Users\WIN 11 PRO\plantguard\data\audio_metadata.csv"
OUT_DIR = r"C:\Users\WIN 11 PRO\plantguard\data\audio_mfcc"

# Parameters
SR = 16000          # sampling rate
N_MFCC = 13         # number of MFCC coefficients
MAX_LEN = 128       # max time frames (pad or cut)

os.makedirs(OUT_DIR, exist_ok=True)

# Load metadata
meta = pd.read_csv(CSV_PATH)

def wav_to_mfcc(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC)
    mfcc = mfcc.T
    if mfcc.shape[0] < MAX_LEN:
        pad = np.zeros((MAX_LEN - mfcc.shape[0], N_MFCC))
        mfcc = np.vstack((mfcc, pad))
    else:
        mfcc = mfcc[:MAX_LEN, :]
    return mfcc

# Extract MFCCs for every audio file
for _, row in tqdm(meta.iterrows(), total=len(meta)):
    file_path = row['file_path']
    label = row['label']
    mfcc = wav_to_mfcc(file_path)
    label_dir = os.path.join(OUT_DIR, label)
    os.makedirs(label_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(file_path))[0]
    np.save(os.path.join(label_dir, base + ".npy"), mfcc)

print("MFCC feature extraction complete.")
print(f"Files saved to: {OUT_DIR}")
