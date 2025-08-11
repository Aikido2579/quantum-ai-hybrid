import torch, torch.nn as nn, torch.optim as optim
import pennylane as qml
from utils.load_features import load_processed_features
import numpy as np

n_qubits = 4
n_layers = 1
dev = qml.device('default.qubit', wires=n_qubits)

@qml.qnode(dev, interface='torch', diff_method='backprop')
def circuit(inputs, weights):
    for i in range(n_qubits):
        qml.RY(inputs[i], wires=i)
    w = weights.reshape(n_layers, n_qubits, 3)
    for l in range(n_layers):
        for q in range(n_qubits):
            qml.RX(w[l,q,0], wires=q)
            qml.RY(w[l,q,1], wires=q)
            qml.RZ(w[l,q,2], wires=q)
        for q in range(n_qubits-1):
            qml.CNOT(wires=[q, q+1])
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

class QuantumLayer(nn.Module):
    def __init__(self, n_qubits, n_layers):
        super().__init__()
        self.weight = nn.Parameter(0.01 * torch.randn(n_layers * n_qubits * 3))

    def forward(self, x):
        outs = []
        for i in range(x.shape[0]):
            outs.append(circuit(x[i], self.weight))
        return torch.stack(outs).float()

class HybridNet(nn.Module):
    def __init__(self, input_dim, n_qubits, n_layers, n_classes=2):
        super().__init__()
        self.fc = nn.Linear(input_dim, n_qubits)
        self.qlayer = QuantumLayer(n_qubits, n_layers)
        self.head = nn.Linear(n_qubits, n_classes)

    def forward(self, x):
        x = torch.tensor(x, dtype=torch.float32)
        x = torch.tanh(self.fc(x)) * np.pi
        q = self.qlayer(x)
        return self.head(q)

def main(processed_dir='data/processed'):
    feats = load_processed_features(processed_dir)
    if 'logs' in feats:
        X = feats['logs'].drop(columns=['student_id']).fillna(0).values
        y = (X.mean(axis=1) > X.mean(axis=1).mean()).astype(int)
    elif 'eeg' in feats:
        X = feats['eeg']
        if X.ndim > 2:
            X = X.reshape(X.shape[0], -1)
        y = (X.mean(axis=1) > np.median(X.mean(axis=1))).astype(int)
    else:
        print('No suitable features found. Exiting.')
        return
    model = HybridNet(X.shape[1], n_qubits, n_layers)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    # simple train loop
    for epoch in range(3):
        model.train()
        logits = model(X)
        loss = loss_fn(logits, torch.tensor(y, dtype=torch.long))
        opt.zero_grad(); loss.backward(); opt.step()
        print(f'Epoch {epoch} loss {loss.item():.4f}')
    print('Hybrid training done')

if __name__ == '__main__':
    main()
