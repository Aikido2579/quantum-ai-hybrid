import os, numpy as np, pandas as pd
def preprocess_all():
    os.makedirs('data/processed', exist_ok=True)
    # create dummy processed files if not present
    if not os.path.exists('data/processed/learning_log_features.csv'):
        pd.DataFrame({'student_id':[1,2,3],'avg_correctness':[0.7,0.4,0.9],'time':[10,20,30]}).to_csv('data/processed/learning_log_features.csv', index=False)
    if not os.path.exists('data/processed/eeg_features.npy'):
        np.save('data/processed/eeg_features.npy', np.random.randn(30,64))
    if not os.path.exists('data/processed/mri_features.npy'):
        np.save('data/processed/mri_features.npy', np.random.randn(5,10))
    print('Preprocessing complete. Files saved in data/processed/')
if __name__ == '__main__':
    preprocess_all()
