# Text Model

import os
import json
import random
import numpy as np
import torch
from pathlib import Path
from collections import Counter

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from datasets import Dataset, DatasetDict
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments,
)

# ----------------------- User-editable paths & hyperparameters -----------------------
FAQ_PATH = r"C:\Users\WIN 11 PRO\plantguard\data\faq.json"
OUT_DIR = r"C:\Users\WIN 11 PRO\plantguard\models\text_distilbert"

MODEL_NAME = "distilbert-base-uncased"
EPOCHS = 3
BATCH_SIZE = 16
LR = 2e-5
SEED = 42
MAX_LENGTH = 128

os.makedirs(OUT_DIR, exist_ok=True)

# ----------------------- Reproducibility -----------------------
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ----------------------- Load FAQ -----------------------
with open(FAQ_PATH, "r", encoding="utf-8") as f:
    faq_raw = json.load(f)

questions_raw = []
answers_raw = []

for entry in faq_raw:
    q = entry.get("question", "")
    a = entry.get("answer", "")
    if not isinstance(q, str) or not isinstance(a, str):
        continue
    q = q.strip()
    a = a.strip()
    if q and a:
        questions_raw.append(q)
        answers_raw.append(a)

if len(questions_raw) == 0:
    raise ValueError(f"No valid FAQ entries found in {FAQ_PATH}")

print(f"Loaded {len(questions_raw)} FAQ pairs from {FAQ_PATH}")

# ----------------------- Ensure >=2 examples per class -----------------------
counter = Counter(answers_raw)
singletons = [ans for ans, cnt in counter.items() if cnt == 1]

if singletons:
    print(f"Found {len(singletons)} singleton answer classes. Duplicating them to enable stratified split.")
    # Duplicate the singleton entries once each
    for singleton in singletons:
        # Find the index of the first occurrence and duplicate its question/answer
        idx = answers_raw.index(singleton)
        questions_raw.append(questions_raw[idx])
        answers_raw.append(answers_raw[idx])

# Recompute counts and print diagnostics
counter_after = Counter(answers_raw)
print("Per-class counts after duplication:")
for ans, cnt in counter_after.items():
    print(f"  - ({cnt:2d}) {ans[:80]}{'...' if len(ans) > 80 else ''}")

# ----------------------- Encode labels -----------------------
le = LabelEncoder()
labels = le.fit_transform(answers_raw)
label2answer = {int(i): s for i, s in enumerate(le.classes_)}
num_labels = len(le.classes_)
print(f"Number of FAQ classes: {num_labels}")

# ----------------------- Train / Validation split (stratified) -----------------------
train_q, val_q, train_y, val_y = train_test_split(
    questions_raw, labels, test_size=0.5, random_state=SEED, stratify=labels
)

print(f"Train size: {len(train_q)}  Validation size: {len(val_q)}")

# ----------------------- Build HuggingFace Datasets -----------------------
train_ds = Dataset.from_dict({"text": train_q, "label": train_y})
val_ds = Dataset.from_dict({"text": val_q, "label": val_y})
ds = DatasetDict({"train": train_ds, "validation": val_ds})

# ----------------------- Tokenizer and preprocessing -----------------------
tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_NAME)

def preprocess(batch):
    enc = tokenizer(batch["text"], truncation=True, padding="max_length", max_length=MAX_LENGTH)
    enc["label"] = batch["label"]
    return enc

ds = ds.map(preprocess, batched=True, remove_columns=["text"])

# ----------------------- Model -----------------------
model = DistilBertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=num_labels)

# ----------------------- Training arguments -----------------------
from transformers import TrainingArguments

training_args = TrainingArguments(
    output_dir=OUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    eval_strategy="epoch",          # modern key for evaluation frequency
    save_strategy="epoch",
    learning_rate=LR,
    logging_dir=os.path.join(OUT_DIR, "logs"),
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    seed=SEED,
    save_total_limit=2,
)

# ----------------------- Metrics -----------------------
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def compute_metrics(p):
    preds = np.argmax(p.predictions, axis=1)
    acc = accuracy_score(p.label_ids, preds)
    pr, re, f1, _ = precision_recall_fscore_support(p.label_ids, preds, average="weighted", zero_division=0)
    return {"accuracy": acc, "precision": pr, "recall": re, "f1": f1}

# ----------------------- Trainer -----------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=ds["train"],
    eval_dataset=ds["validation"],
    compute_metrics=compute_metrics,
)

# ----------------------- Train -----------------------
trainer.train()

# ----------------------- Save model, tokenizer, label mapping -----------------------
trainer.save_model(OUT_DIR)
tokenizer.save_pretrained(OUT_DIR)

with open(os.path.join(OUT_DIR, "label2answer.json"), "w", encoding="utf-8") as f:
    json.dump(label2answer, f, indent=2, ensure_ascii=False)

print("Text model and tokenizer saved to:", OUT_DIR)
print("Label mapping saved to:", os.path.join(OUT_DIR, "label2answer.json"))
