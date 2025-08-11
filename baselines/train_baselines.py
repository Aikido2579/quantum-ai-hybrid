import argparse
from utils.load_features import load_processed_features
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import numpy as np, pandas as pd, os

def prepare_data(features):
    if 'logs' in features:
        df = features['logs']
        if 'label' not in df.columns:
            df['label'] = (df['avg_correctness'] > df['avg_correctness'].mean()).astype(int)
        X = df.drop(columns=['student_id','label'], errors='ignore').fillna(0).values
        y = df['label'].astype(int).values
        groups = df.get('student_id', pd.Series(range(len(y)))).values
        return X, y, groups
    if 'eeg' in features:
        X = features['eeg']
        if X.ndim > 2:
            X = X.reshape(X.shape[0], -1)
        y = (np.mean(X, axis=1) > np.median(np.mean(X, axis=1))).astype(int)
        groups = np.arange(len(y))
        return X, y, groups
    raise RuntimeError('No features found')

def main(processed_dir='data/processed'):
    features = load_processed_features(processed_dir)
    X, y, groups = prepare_data(features)
    print('X shape', X.shape, 'y shape', y.shape)
    n_splits = min(3, max(2, len(groups)//2))
    gkf = GroupKFold(n_splits=n_splits)
    models = {
        'logreg': Pipeline([('scaler', StandardScaler()), ('clf', LogisticRegression(max_iter=2000))]),
        'rf': Pipeline([('scaler', StandardScaler()), ('clf', RandomForestClassifier(n_estimators=50))])
    }
    scoring = ['accuracy']
    for name, model in models.items():
        try:
            cv = cross_validate(model, X, y, cv=gkf.split(X,y,groups), scoring=scoring)
            print(name, {k: v.mean() for k,v in cv.items()})
        except Exception as e:
            print('Model', name, 'failed with', e)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--processed_dir', default='data/processed')
    args = parser.parse_args()
    main(args.processed_dir)
