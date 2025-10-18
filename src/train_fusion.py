import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models
import numpy as np
from transformers import DistilBertModel, DistilBertTokenizerFast
from tqdm import tqdm

VISION_MODEL_PATH = r"C:\Users\WIN 11 PRO\plantguard\models\resnet50_plant.pth"
AUDIO_MODEL_PATH = r"C:\Users\WIN 11 PRO\plantguard\models\audio_cnnlstm.pth"
TEXT_MODEL_PATH = r"C:\Users\WIN 11 PRO\plantguard\models\text_distilbert"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 10
BATCH_SIZE = 8
LR = 1e-4

class VisionEncoder(nn.Module):
    def __init__(self, model_path):
        super().__init__()
        model = models.resnet50(weights=None)
        num_ftrs = model.fc.in_features
        model.fc = nn.Identity()
        state_dict = torch.load(model_path, map_location=DEVICE)
        filtered_dict = {k: v for k, v in state_dict.items() if not k.startswith("fc.")}
        model.load_state_dict(filtered_dict, strict=False)
        self.encoder = model
    def forward(self, x):
        with torch.no_grad():
            x = self.encoder(x)
        return x

class AudioEncoder(nn.Module):
    def __init__(self, model_path):
        super().__init__()
        from train_audio import CNNLSTM
        self.model = CNNLSTM(num_classes=6)
        state = torch.load(model_path, map_location=DEVICE)
        self.model.load_state_dict(state)
        self.model.to(DEVICE)
        self.model.eval()
    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = x.to(DEVICE)
        with torch.no_grad():
            b, c, t, f = x.shape
            cnn_out = self.model.cnn(x)
            cnn_out = cnn_out.permute(0, 2, 1, 3).contiguous()
            seq = cnn_out.view(b, cnn_out.shape[1], -1)
            _, (hn, _) = self.model.lstm(seq)
            feats = hn[-1]
        return feats

class TextEncoder(nn.Module):
    def __init__(self, model_dir):
        super().__init__()
        self.bert = DistilBertModel.from_pretrained(model_dir)
        self.tokenizer = DistilBertTokenizerFast.from_pretrained(model_dir)
        self.projection = nn.Linear(768, 256)
    def forward(self, text_list):
        enc = self.tokenizer(text_list, return_tensors="pt", padding=True, truncation=True, max_length=128)
        input_ids, attn = enc["input_ids"].to(DEVICE), enc["attention_mask"].to(DEVICE)
        with torch.no_grad():
            out = self.bert(input_ids=input_ids, attention_mask=attn)
            cls = out.last_hidden_state[:, 0, :]
        proj = self.projection(cls)
        return proj

class FusionDummyDataset(Dataset):
    def __init__(self, n_samples=60, n_classes=6):
        super().__init__()
        self.n_samples = n_samples
        self.n_classes = n_classes
        self.labels = np.random.randint(0, n_classes, n_samples)
        self.fake_texts = ["tomato leaf disease" for _ in range(n_samples)]
        self.vision_data = torch.randn(n_samples, 3, 224, 224)
        self.audio_data = torch.randn(n_samples, 1, 128, 13)
    def __len__(self):
        return self.n_samples
    def __getitem__(self, idx):
        return (
            self.vision_data[idx],
            self.audio_data[idx],
            self.fake_texts[idx],
            torch.tensor(self.labels[idx], dtype=torch.long),
        )

class FusionNet(nn.Module):
    def __init__(self, vision_dim=2048, audio_dim=128, text_dim=256, num_classes=6):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(vision_dim + audio_dim + text_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
    def forward(self, v, a, t):
        fused = torch.cat([v, a, t], dim=1)
        return self.fc(fused)

def train_fusion():
    v_enc = VisionEncoder(VISION_MODEL_PATH).to(DEVICE)
    a_enc = AudioEncoder(AUDIO_MODEL_PATH).to(DEVICE)
    t_enc = TextEncoder(TEXT_MODEL_PATH).to(DEVICE)
    fusion_model = FusionNet(num_classes=6).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(fusion_model.parameters(), lr=LR)
    dataset = FusionDummyDataset()
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    for epoch in range(EPOCHS):
        fusion_model.train()
        total_loss = 0
        for v_imgs, a_feats, texts, labels in tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            v_imgs, a_feats, labels = v_imgs.to(DEVICE), a_feats.to(DEVICE), labels.to(DEVICE)
            v_emb = v_enc(v_imgs)
            a_emb = a_enc(a_feats)
            t_emb = t_enc(texts)
            outputs = fusion_model(v_emb, a_emb, t_emb)
            loss = criterion(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch+1}: Avg Loss={avg_loss:.4f}")
    os.makedirs(r"C:\Users\WIN 11 PRO\plantguard\models", exist_ok=True)
    torch.save(fusion_model.state_dict(), r"C:\Users\WIN 11 PRO\plantguard\models\fusion_model.pth")
    print("Fusion model saved to models/fusion_model.pth")

if __name__ == "__main__":
    train_fusion()
