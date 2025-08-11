import numpy as np
import pandas as pd
import os

def load_processed_features(base_dir='data/processed'):
    out = {}
    mri = os.path.join(base_dir, 'mri_features.npy')
    eeg = os.path.join(base_dir, 'eeg_features.npy')
    logs = os.path.join(base_dir, 'learning_log_features.csv')
    if os.path.exists(mri):
        out['mri'] = np.load(mri, allow_pickle=True)
    if os.path.exists(eeg):
        out['eeg'] = np.load(eeg, allow_pickle=True)
    if os.path.exists(logs):
        out['logs'] = pd.read_csv(logs)
    return out
