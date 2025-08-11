import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
from utils.load_features import load_processed_features

class SimpleCNN(nn.Module):
    def __init__(self, n_channels, n_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, n_classes)
        )
    def forward(self, x):
        return self.net(x)

def main(processed_dir='data/processed', epochs=5):
    features = load_processed_features(processed_dir)
    if 'eeg' not in features:
        print('No EEG features found (eeg.npy). Exiting.')
        return
    X = features['eeg']
    if X.ndim == 1:
        X = np.expand_dims(X, 0)
    # ensure shape (n_samples, n_channels, seq)
    if X.ndim == 2:
        X = X.reshape(X.shape[0], 1, X.shape[1])
    y = (X.mean(axis=(1,2)) > np.median(X.mean(axis=(1,2)))).astype(int)
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)
    ds = TensorDataset(X_t, y_t)
    loader = DataLoader(ds, batch_size=8, shuffle=True)
    model = SimpleCNN(n_channels=X_t.shape[1])
    opt = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        model.train()
        total = 0
        for xb, yb in loader:
            logits = model(xb)
            loss = loss_fn(logits, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item()
        print(f'Epoch {epoch} loss {total/len(loader):.4f}')
    print('Done')

if __name__ == '__main__':
    main()
