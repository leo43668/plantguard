# app
import sys
import os
sys.path.append(os.path.join(os.getcwd(), "src"))

import io
import json
import torch
import torch.nn as nn
import numpy as np
import streamlit as st
from PIL import Image
import librosa
import soundfile as sf
import torchvision.transforms as T
from torchvision import models
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification, DistilBertModel
from pathlib import Path
from train_audio import CNNLSTM  # requires train_audio.py to be importable (in src/)
import warnings
warnings.filterwarnings("ignore")

# CONFIG: paths (adjust only if you moved files)
ROOT = Path(r"C:\Users\WIN 11 PRO\plantguard")
MODELS_DIR = ROOT / "models"
VISION_CLASSIFIER_PATH = MODELS_DIR / "resnet50_plant.pth"
VISION_EMBED_PATH = MODELS_DIR / "resnet50_plant.pth"  # same checkpoint, used differently
AUDIO_MODEL_PATH = MODELS_DIR / "audio_cnnlstm.pth"
TEXT_MODEL_DIR = MODELS_DIR / "text_distilbert"       # folder with tokenizer + model + label2answer.json
FUSION_MODEL_PATH = MODELS_DIR / "fusion_model.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# CLASSES: must match your vision dataset ImageFolder order
CLASS_NAMES = [
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___healthy"
]

# Recommended treatments mapping (short)
RECOMMENDATIONS = {
    "Tomato___healthy": "No treatment required. Monitor and maintain good practices.",
    "Tomato___Early_blight": "Remove infected leaves, improve airflow, apply recommended fungicide.",
    "Tomato___Late_blight": "Remove infected plants, avoid overhead irrigation, apply appropriate fungicide.",
    "Potato___healthy": "No treatment required. Maintain crop rotation and soil health.",
    "Potato___Early_blight": "Remove affected foliage, rotate crops, consider copper fungicide.",
    "Potato___Late_blight": "Destroy infected plants and apply registered fungicides; improve drainage."
}

# IMAGE: preprocessing for classifier and embedding
IMG_SIZE = 224
vision_transform = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225])
])

# AUDIO MFCC params used in training
SR = 16000
N_MFCC = 13
MAX_LEN = 128

# UTILS
def softmax(x):
    ex = np.exp(x - np.max(x))
    return ex / ex.sum()

def load_image(img_bytes):
    return Image.open(io.BytesIO(img_bytes)).convert("RGB")

def ensure_models_exist():
    missing = []
    for p in [VISION_CLASSIFIER_PATH, AUDIO_MODEL_PATH, TEXT_MODEL_DIR, FUSION_MODEL_PATH]:
        # TEXT_MODEL_DIR is folder; check folder existence
        if p == TEXT_MODEL_DIR:
            if not p.exists() or not any(p.iterdir()):
                missing.append(str(p))
        else:
            if not Path(p).exists():
                missing.append(str(p))
    return missing

# VISION: classifier (full ResNet with fc) for single-modality predictions
def build_vision_classifier(num_classes=len(CLASS_NAMES)):
    model = models.resnet50(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    return model

# VISION: encoder for embeddings (backbone)
class VisionEncoder(nn.Module):
    def __init__(self, checkpoint_path):
        super().__init__()
        model = models.resnet50(weights=None)
        model.fc = nn.Identity()
        state = torch.load(checkpoint_path, map_location=DEVICE)
        # filter fc if present
        state = {k: v for k, v in state.items() if not k.startswith("fc.")}
        model.load_state_dict(state, strict=False)
        self.model = model.to(DEVICE)
        self.model.eval()
    def encode(self, imgs_tensor):
        with torch.no_grad():
            feats = self.model(imgs_tensor.to(DEVICE))
        return feats.cpu()

# AUDIO: encoder + classifier loader
class AudioModule:
    def __init__(self, model_path):
        self.model = CNNLSTM(num_classes=len(CLASS_NAMES))
        self.model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        self.model.to(DEVICE)
        self.model.eval()
    def predict_probs(self, mfcc_tensor):
        # mfcc_tensor: torch tensor shape (1, 1, MAX_LEN, N_MFCC) or (1, MAX_LEN, N_MFCC)
        if mfcc_tensor.dim() == 3:
            mfcc_tensor = mfcc_tensor.unsqueeze(1)
        mfcc_tensor = mfcc_tensor.to(DEVICE)
        with torch.no_grad():
            logits = self.model(mfcc_tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        return probs
    def embed(self, mfcc_tensor):
        # extract LSTM hidden state embedding same as in train_audio forward end
        if mfcc_tensor.dim() == 3:
            mfcc_tensor = mfcc_tensor.unsqueeze(1)
        mfcc_tensor = mfcc_tensor.to(DEVICE)
        with torch.no_grad():
            cnn_out = self.model.cnn(mfcc_tensor)
            cnn_out = cnn_out.permute(0, 2, 1, 3).contiguous()
            seq = cnn_out.view(cnn_out.size(0), cnn_out.size(1), -1)
            _, (hn, _) = self.model.lstm(seq)
            emb = hn[-1].cpu()
        return emb  # (1, hidden_size)

# TEXT: classifier and encoder
class TextModule:
    def __init__(self, model_dir):
        self.label2answer = {}
        mapping_path = Path(model_dir) / "label2answer.json"
        if mapping_path.exists():
            with open(mapping_path, "r", encoding="utf-8") as f:
                self.label2answer = json.load(f)
        # load classifier if exists
        classifier_file = Path(model_dir) / "pytorch_model.bin"
        self.has_classifier = classifier_file.exists()
        if self.has_classifier:
            self.tokenizer = DistilBertTokenizerFast.from_pretrained(model_dir)
            self.classifier = DistilBertForSequenceClassification.from_pretrained(model_dir).to(DEVICE)
            self.classifier.eval()
        # encoder: DistilBERT base (model_dir also contains weights)
        self.bert_tokenizer = DistilBertTokenizerFast.from_pretrained(model_dir)
        self.bert = DistilBertModel.from_pretrained(model_dir).to(DEVICE)
        self.proj = nn.Linear(768, 256).to(DEVICE)
        self.bert.eval()
    def predict_probs(self, text):
        if not self.has_classifier:
            # fallback: return uniform
            n = len(self.label2answer)
            return np.ones(n) / n
        enc = self.tokenizer([text], truncation=True, padding=True, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out = self.classifier(**enc)
            probs = torch.softmax(out.logits, dim=1).cpu().numpy()[0]
        return probs
    def embed(self, text):
        enc = self.bert_tokenizer([text], truncation=True, padding=True, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out = self.bert(**enc)
            cls = out.last_hidden_state[:, 0, :].cpu()
        proj = self.proj(cls.to(DEVICE)).cpu()
        return proj  # (1, 256)
    def answer_from_label(self, label_idx):
        return self.label2answer.get(str(label_idx)) or self.label2answer.get(int(label_idx)) or "No answer available."

# FUSION: load fusion network architecture matching training
class FusionNet(nn.Module):
    def __init__(self, vision_dim=2048, audio_dim=128, text_dim=256, num_classes=len(CLASS_NAMES)):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(vision_dim + audio_dim + text_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
    def forward(self, v, a, t):
        x = torch.cat([v, a, t], dim=1)
        return self.fc(x)

# AUDIO MFCC extraction
def wav_to_mfcc_array(wav_bytes):
    y, sr = sf.read(io.BytesIO(wav_bytes))
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        y = librosa.resample(y.astype(float), orig_sr=sr, target_sr=SR)
        sr = SR
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, n_fft=512, hop_length=160)
    mfcc = mfcc.T
    if mfcc.shape[0] < MAX_LEN:
        pad = np.zeros((MAX_LEN - mfcc.shape[0], N_MFCC))
        mfcc = np.vstack([mfcc, pad])
    else:
        mfcc = mfcc[:MAX_LEN, :]
    return mfcc.astype(np.float32)

# APP init: load modules (lazy singletons)
@st.cache_resource
def load_modules():
    missing = ensure_models_exist()
    modules = {}
    if missing:
        modules['missing'] = missing
        return modules
    # vision classifier
    vision_clf = build_vision_classifier()
    vision_clf.load_state_dict(torch.load(VISION_CLASSIFIER_PATH, map_location=DEVICE))
    vision_clf.to(DEVICE)
    vision_clf.eval()
    # vision encoder
    vision_enc = VisionEncoder(VISION_EMBED_PATH)
    # audio module
    audio_mod = AudioModule(str(AUDIO_MODEL_PATH))
    # text module
    text_mod = TextModule(str(TEXT_MODEL_DIR))
    # fusion
    fusion = FusionNet().to(DEVICE)
    fusion.load_state_dict(torch.load(FUSION_MODEL_PATH, map_location=DEVICE))
    fusion.eval()
    modules.update({
        "vision_clf": vision_clf,
        "vision_enc": vision_enc,
        "audio": audio_mod,
        "text": text_mod,
        "fusion": fusion,
        "missing": []
    })
    return modules

modules = load_modules()
if modules.get("missing"):
    st.error("Missing model files: " + ", ".join(modules["missing"]))
    st.stop()

vision_clf = modules["vision_clf"]
vision_enc = modules["vision_enc"]
audio_mod = modules["audio"]
text_mod = modules["text"]
fusion_net = modules["fusion"]

st.set_page_config(page_title="PlantGuard - Multimodal Chatbot", layout="wide")
st.title("PlantGuard — Early Plant Disease Detection (Multimodal)")

col1, col2 = st.columns(2)

with col1:
    st.header("Image (Visual)")
    img_file = st.file_uploader("Upload leaf image (jpg, png)", type=["jpg", "jpeg", "png"])
    if img_file is not None:
        img_bytes = img_file.read()
        img = load_image(img_bytes)
        st.image(img, caption="Uploaded image", use_column_width=True)
        # preprocess
        img_t = vision_transform(img).unsqueeze(0).to(DEVICE)
        with st.spinner("Running vision classifier..."):
            with torch.no_grad():
                logits = vision_clf(img_t)
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
                top_idx = int(np.argmax(probs))
                st.write("Vision prediction:", CLASS_NAMES[top_idx], f"({probs[top_idx]*100:.1f}% confidence)")
                # also embedding
                emb_v = vision_enc.encode(img_t).to(DEVICE)
        st.write("Recommended action:", RECOMMENDATIONS.get(CLASS_NAMES[top_idx], "No recommendation."))

with col2:
    st.header("Audio (Speech) Input")
    audio_file = st.file_uploader("Upload WAV audio (speech description)", type=["wav"])
    if audio_file is not None:
        audio_bytes = audio_file.read()
        try:
            mfcc = wav_to_mfcc_array(audio_bytes)  # shape (MAX_LEN, N_MFCC)
        except Exception as e:
            st.error("Could not process audio: " + str(e))
            mfcc = None
        if mfcc is not None:
            st.audio(audio_bytes)
            mfcc_tensor = torch.tensor(mfcc, dtype=torch.float32).unsqueeze(0)  # (1, MAX_LEN, N_MFCC)
            # audio classifier probabilities
            probs_a = audio_mod.predict_probs(mfcc_tensor)
            top_a = int(np.argmax(probs_a))
            st.write("Audio prediction:", CLASS_NAMES[top_a], f"({probs_a[top_a]*100:.1f}% confidence)")
            emb_a = audio_mod.embed(mfcc_tensor).to(DEVICE)

st.header("Text (FAQ)")
query = st.text_input("Enter a question about plant care or symptoms")
if st.button("Get answer"):
    if not query:
        st.warning("Enter a question first")
    else:
        probs_t = text_mod.predict_probs(query)
        top_t = int(np.argmax(probs_t))
        # If label2answer exists, use it. Else fallback to label mapping by index order.
        answer_text = text_mod.answer_from_label(top_t) if text_mod.label2answer else "No answer available."
        st.write("Text model selected answer:", answer_text)
        emb_t = text_mod.embed(query).to(DEVICE)

st.markdown("---")
st.header("Multimodal Fusion Prediction")
if st.button("Run multimodal fusion"):
    # require at least one mode embeddings; if missing, compute from available inputs
    try:
        # ensure embeddings available: emb_v, emb_a, emb_t
        missing_modalities = []
        if 'emb_v' not in locals():
            # if image uploaded compute embedding
            if img_file is not None:
                img_t = vision_transform(load_image(img_bytes)).unsqueeze(0).to(DEVICE)
                emb_v = vision_enc.encode(img_t).to(DEVICE)
            else:
                missing_modalities.append("vision")
        if 'emb_a' not in locals():
            if audio_file is not None and mfcc is not None:
                emb_a = audio_mod.embed(torch.tensor(mfcc, dtype=torch.float32).unsqueeze(0)).to(DEVICE)
            else:
                missing_modalities.append("audio")
        if 'emb_t' not in locals():
            if query:
                emb_t = text_mod.embed(query).to(DEVICE)
            else:
                missing_modalities.append("text")
        if missing_modalities:
            st.warning("Missing modalities for fusion: " + ", ".join(missing_modalities) + ". Provide at least one.")
        else:
            v = emb_v.to(DEVICE)
            a = emb_a.to(DEVICE)
            t = emb_t.to(DEVICE)
            # ensure shapes: (1, dim)
            v = v.view(1, -1) if v.dim() > 1 else v.unsqueeze(0)
            a = a.view(1, -1) if a.dim() > 1 else a.unsqueeze(0)
            t = t.view(1, -1) if t.dim() > 1 else t.unsqueeze(0)
            with torch.no_grad():
                logits = fusion_net(v, a, t)
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
                top = int(np.argmax(probs))
                st.write("Fused prediction:", CLASS_NAMES[top], f"({probs[top]*100:.1f}% confidence)")
                st.write("Recommended action:", RECOMMENDATIONS.get(CLASS_NAMES[top], "No recommendation."))
    except Exception as e:
        st.error("Fusion error: " + str(e))

st.markdown("### Notes")
st.markdown(
    "- Vision uses ResNet50 fine-tuned on PlantVillage subset. "
    "- Audio uses MFCC + CNN-LSTM. "
    "- Text uses DistilBERT classifier and DistilBERT embeddings. "
    "- Fusion concatenates embeddings and passes through an MLP."
)
