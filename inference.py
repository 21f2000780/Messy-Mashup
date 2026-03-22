import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import librosa
from tqdm import tqdm

from utils import (
    GENRES, STEMS, DEVICE, SR_CNN, SR_AST, CLIP_SAMPLES,
    index_to_genre, set_seed,
    load_audio, normalize, audio_to_mel, pad_or_trim,
    random_crop, center_crop, crop_at,
    get_feature_extractor, to_ast_input,
)

set_seed(42)

BASE_PATH = "/kaggle/input/jan-2026-dl-gen-ai-project/messy_mashup"


# ── CNN / CRNN model definitions (must match train.py exactly) ────────────────

class CNNImproved(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1,   32,  3, padding=1), nn.BatchNorm2d(32),  nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32,  64,  3, padding=1), nn.BatchNorm2d(64),  nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64,  128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc  = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.fc(self.gap(self.conv(x)))


class CRNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1,   32,  3, padding=1), nn.BatchNorm2d(32),  nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32,  64,  3, padding=1), nn.BatchNorm2d(64),  nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64,  128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
        )
        self.freq_pool = nn.AdaptiveAvgPool2d((1, None))
        self.gru = nn.GRU(input_size=256, hidden_size=128, num_layers=2,
                          batch_first=True, dropout=0.3, bidirectional=False)
        self.fc = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.freq_pool(x).squeeze(2).permute(0, 2, 1)
        _, hidden = self.gru(x)
        return self.fc(hidden[-1])


# ── CNN / CRNN inference ──────────────────────────────────────────────────────

def run_cnn_inference(model_type="cnn"):
    checkpoint_path = f"/kaggle/input/models/kashishvijayvergiya/{model_type}/pytorch/default/1/{model_type}.pth"

    ckpt = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    label_classes = ckpt["label_classes"]

    model = CNNImproved(len(label_classes)) if model_type == "cnn" else CRNN(len(label_classes))
    model.load_state_dict(ckpt["model_state"])
    model.to(DEVICE).eval()
    print(f"loaded {model_type} — val_f1 at save time: {ckpt['val_f1']:.4f}")

    test_df = pd.read_csv(os.path.join(BASE_PATH, "test.csv"))

    X_test, test_ids = [], []
    for _, row in tqdm(test_df.iterrows(), total=len(test_df)):
        try:
            y, sr = librosa.load(os.path.join(BASE_PATH, row["filename"]), sr=SR_CNN, duration=15)
            y     = y / (np.max(np.abs(y)) + 1e-6)
            mel   = pad_or_trim(audio_to_mel(y, sr))
            X_test.append(mel)
            test_ids.append(row["id"])
        except:
            continue

    X_test = torch.tensor(np.array(X_test)).unsqueeze(1).float()

    all_preds = []
    with torch.no_grad():
        for i in range(0, len(X_test), 32):
            batch = X_test[i:i+32].to(DEVICE)
            preds = torch.argmax(model(batch), dim=1)
            all_preds.extend(preds.cpu().numpy())

    submission = pd.DataFrame({
        "id"   : test_ids,
        "genre": [label_classes[p] for p in all_preds]
    })
    submission.to_csv("/kaggle/working/submission.csv", index=False)
    print("saved submission.csv")
    print(submission["genre"].value_counts())


# ── AST inference with TTA ────────────────────────────────────────────────────

def predict_one_file(waveform, model, feature_extractor, num_crops=10):
    # instead of one prediction per file we take multiple crops and average the probabilities
    # this reduces randomness and consistently adds ~1-2% F1 — called Test Time Augmentation (TTA)
    crops = [
        crop_at(waveform, "start"),
        crop_at(waveform, "center"),
        crop_at(waveform, "end"),
    ]
    # fill the rest with random crops
    while len(crops) < num_crops:
        crops.append(random_crop(waveform))

    probs_sum = None
    for crop in crops:
        crop = normalize(crop) * random.uniform(0.9, 1.1)
        x    = to_ast_input(crop, feature_extractor).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            probs = torch.softmax(model(input_values=x).logits, dim=1)
        p         = probs.cpu().numpy()
        probs_sum = p if probs_sum is None else probs_sum + p

    return int(np.argmax(probs_sum / num_crops, axis=1)[0])


def run_ast_inference(num_crops=10):
    from transformers import ASTForAudioClassification

    MODEL_PATH = "/kaggle/input/models/kashishvijayvergiya/ast-model-v2/pytorch/default/1/ast_model_2.pth"

    model = ASTForAudioClassification.from_pretrained(
        "MIT/ast-finetuned-audioset-10-10-0.4593",
        num_labels=10,
        ignore_mismatched_sizes=True,
    )
    ckpt = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(DEVICE).eval()
    print(f"loaded AST — val_f1 at save time: {ckpt['val_f1']:.4f}")

    feature_extractor = get_feature_extractor()
    test_df           = pd.read_csv(os.path.join(BASE_PATH, "test.csv"))

    ids, preds = [], []
    for row in tqdm(test_df.itertuples(), total=len(test_df), desc=f"TTA x{num_crops}"):
        waveform = load_audio(os.path.join(BASE_PATH, row.filename), SR_AST)
        pred_idx = predict_one_file(waveform, model, feature_extractor, num_crops)
        ids.append(int(row.id))
        preds.append(index_to_genre[pred_idx])

    submission = pd.DataFrame({"id": ids, "genre": preds})
    submission.to_csv("/kaggle/working/submission.csv", index=False)
    print("saved submission.csv")
    print(submission["genre"].value_counts())


# run whichever you need
if __name__ == "__main__":
    # run_cnn_inference(model_type="cnn")
    # run_cnn_inference(model_type="crnn")
    run_ast_inference(num_crops=10)
