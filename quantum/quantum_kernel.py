import pennylane as qml
import numpy as np
from utils.load_features import load_processed_features
from sklearn.svm import SVC

def state_prep(x, n_qubits):
    for i in range(n_qubits):
        qml.RY(x[i % len(x)], wires=i)

def kernel_matrix(X1, X2, n_qubits=4):
    dev = qml.device('default.qubit', wires=n_qubits)
    @qml.qnode(dev)
    def psi(x):
        state_prep(x, n_qubits)
        return qml.state()
    K = np.zeros((len(X1), len(X2)))
    for i,x in enumerate(X1):
        for j,y in enumerate(X2):
            v1 = psi(x)
            v2 = psi(y)
            K[i,j] = np.abs(np.vdot(v1, v2))**2
    return K

def main(processed_dir='data/processed'):
    feats = load_processed_features(processed_dir)
    if 'eeg' in feats:
        X = feats['eeg']
        if X.ndim > 2:
            X = X.reshape(X.shape[0], -1)
        X_small = X[:10]
        K = kernel_matrix(X_small, X_small, n_qubits=3)
        svm = SVC(kernel='precomputed')
        y = (X_small.mean(axis=1) > np.median(X_small.mean(axis=1))).astype(int)
        svm.fit(K, y)
        print('Quantum kernel + SVM toy run successful.')
    else:
        print('No EEG data found for kernel demo.')

if __name__ == '__main__':
    main()
