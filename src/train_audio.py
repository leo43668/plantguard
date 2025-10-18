# Build the Audio Dataset Loader and CNN–LSTM Model
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm
import matplotlib.pyplot as plt

# Paths
MFCC_DIR = r"C:\Users\WIN 11 PRO\plantguard\data\audio_mfcc"
EPOCHS = 20
BATCH_SIZE = 16
LR = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------- Dataset Class -----------------------
class AudioDataset(Dataset):
    def __init__(self, root_dir):
        self.samples = []
        self.labels = []
        self.label_encoder = LabelEncoder()

        # Collect all npy files and their labels
        for label in os.listdir(root_dir):
            label_path = os.path.join(root_dir, label)
            if not os.path.isdir(label_path):
                continue
            for file in os.listdir(label_path):
                if file.endswith(".npy"):
                    self.samples.append(os.path.join(label_path, file))
                    self.labels.append(label)

        self.labels = self.label_encoder.fit_transform(self.labels)
        print("Classes:", self.label_encoder.classes_)
        self.num_classes = len(self.label_encoder.classes_)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        mfcc_path = self.samples[idx]
        label = self.labels[idx]
        mfcc = np.load(mfcc_path)
        # shape: (time, features)
        mfcc = np.expand_dims(mfcc, axis=0)  # add channel dimension
        return torch.tensor(mfcc, dtype=torch.float32), torch.tensor(label, dtype=torch.long)

# ----------------------- Model Definition -----------------------
class CNNLSTM(nn.Module):
    def __init__(self, num_classes):
        super(CNNLSTM, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(32, 64, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d((2, 2))
        )
        self.lstm = nn.LSTM(input_size=(13 // 4) * 64, hidden_size=128, batch_first=True)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        # x shape: (batch, 1, time, features)
        b, c, t, f = x.shape
        x = self.cnn(x)
        x = x.permute(0, 2, 1, 3).contiguous()  # (batch, time, channels, features)
        x = x.view(b, x.shape[1], -1)           # (batch, time, features)
        _, (hn, _) = self.lstm(x)
        out = self.fc(hn[-1])
        return out

# ----------------------- Training Function -----------------------
def train_model(model, train_loader, val_loader, epochs, lr):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.to(DEVICE)

    train_losses, val_losses = [], []

    for epoch in range(epochs):
        model.train()
        running_loss = 0
        for mfccs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            mfccs, labels = mfccs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(mfccs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        avg_train_loss = running_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # Validation
        model.eval()
        val_loss = 0
        all_preds, all_labels = [], []
        with torch.no_grad():
            for mfccs, labels in val_loader:
                mfccs, labels = mfccs.to(DEVICE), labels.to(DEVICE)
                outputs = model(mfccs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                preds = torch.argmax(outputs, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        avg_val_loss = val_loss / len(val_loader)
        val_losses.append(avg_val_loss)

        print(f"Epoch {epoch+1}: Train Loss={avg_train_loss:.4f}, Val Loss={avg_val_loss:.4f}")

    # Final evaluation
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds))
    print("\nConfusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))

    # Plot training curve
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.legend()
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Audio CNN-LSTM Training Loss")
    plt.show()

    # Save model
    torch.save(model.state_dict(), r"C:\Users\WIN 11 PRO\plantguard\models\audio_cnnlstm.pth")
    print("Model saved to models/audio_cnnlstm.pth")

# ----------------------- Run Training -----------------------
if __name__ == "__main__":
    full_dataset = AudioDataset(MFCC_DIR)
    n = len(full_dataset)
    n_train = int(0.8 * n)
    n_val = n - n_train
    train_ds, val_ds = torch.utils.data.random_split(full_dataset, [n_train, n_val])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = CNNLSTM(num_classes=full_dataset.num_classes)
    train_model(model, train_loader, val_loader, epochs=EPOCHS, lr=LR)
