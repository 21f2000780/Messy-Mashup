import os
import random
import numpy as np
import torch
import torch.nn as nn
import librosa
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score
from tqdm import tqdm
import wandb

from utils import (
    GENRES, STEMS, DEVICE, SR_CNN, SR_AST, CLIP_SAMPLES,
    index_to_genre, genre_to_index,
    set_seed, load_audio, normalize, audio_to_mel, pad_or_trim,
    random_crop, center_crop, get_feature_extractor, to_ast_input,
)

set_seed(42)

BASE_PATH = "/kaggle/input/jan-2026-dl-gen-ai-project/messy_mashup"
DATA_PATH = os.path.join(BASE_PATH, "genres_stems")
NOISE_DIR = os.path.join(BASE_PATH, "ESC-50-master", "audio")


# ── CNN and CRNN dataset ──────────────────────────────────────────────────────

class MelDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def build_mel_dataset():
    X, y_labels = [], []
    for genre in GENRES:
        genre_path = os.path.join(DATA_PATH, genre)
        for song in tqdm(os.listdir(genre_path), desc=genre):
            song_path = os.path.join(genre_path, song)
            try:
                d, _ = librosa.load(os.path.join(song_path, "drums.wav"),  sr=SR_CNN, duration=15)
                b, _ = librosa.load(os.path.join(song_path, "bass.wav"),   sr=SR_CNN, duration=15)
                v, _ = librosa.load(os.path.join(song_path, "vocals.wav"), sr=SR_CNN, duration=15)
                o, _ = librosa.load(os.path.join(song_path, "other.wav"),  sr=SR_CNN, duration=15)
                mix  = d + b + v + o
                mix  = mix / (np.max(np.abs(mix)) + 1e-6)
                mel  = pad_or_trim(audio_to_mel(mix, SR_CNN))
                X.append(mel)
                y_labels.append(genre)
            except:
                continue
    return np.array(X), np.array(y_labels)


# ── CNN model ─────────────────────────────────────────────────────────────────

class CNNImproved(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1,   32,  3, padding=1), nn.BatchNorm2d(32),  nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32,  64,  3, padding=1), nn.BatchNorm2d(64),  nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64,  128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2),
        )
        # AdaptiveAvgPool instead of Flatten — reduces input to FC from 163k → 256, stops overfitting
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc  = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Dropout(0.4),  # 0.4 worked better than 0.3 or 0.5 in our runs
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.fc(self.gap(self.conv(x)))


def train_cnn():
    print("Building dataset...")
    X, y_labels = build_mel_dataset()

    le        = LabelEncoder()
    y_encoded = le.fit_transform(y_labels)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42
    )

    X_train = torch.tensor(X_train).unsqueeze(1).float()
    X_val   = torch.tensor(X_val).unsqueeze(1).float()
    y_train = torch.tensor(y_train).long()
    y_val   = torch.tensor(y_val).long()

    train_loader = DataLoader(MelDataset(X_train, y_train), batch_size=32, shuffle=True)
    val_loader   = DataLoader(MelDataset(X_val,   y_val),   batch_size=32)

    model     = CNNImproved(num_classes=len(le.classes_)).to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)  # label smoothing stops the model being too confident
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    # OneCycleLR warms up the lr then decays it — much better than a fixed lr
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.001, steps_per_epoch=len(train_loader), epochs=20
    )

    wandb.init(project="messy-mashup-genre", name="cnn-improved",
               config={"epochs": 20, "lr": 0.001, "batch_size": 32, "dropout": 0.4})

    best_val_f1 = 0.0
    for epoch in range(20):
        model.train()
        train_preds, train_true, train_loss = [], [], 0

        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
            optimizer.zero_grad()
            out  = model(X_b)
            loss = criterion(out, y_b)
            loss.backward()
            optimizer.step()
            scheduler.step()
            train_loss  += loss.item()
            train_preds += torch.argmax(out, 1).cpu().tolist()
            train_true  += y_b.cpu().tolist()

        model.eval()
        val_preds, val_true = [], []
        with torch.no_grad():
            for X_b, y_b in val_loader:
                out = model(X_b.to(DEVICE))
                val_preds += torch.argmax(out, 1).cpu().tolist()
                val_true  += y_b.tolist()

        train_f1 = f1_score(train_true, train_preds, average="macro")
        val_f1   = f1_score(val_true,   val_preds,   average="macro")
        avg_loss = train_loss / len(train_loader)

        print(f"Epoch {epoch+1}/20  loss={avg_loss:.4f}  train_f1={train_f1:.4f}  val_f1={val_f1:.4f}")
        wandb.log({"epoch": epoch+1, "train_loss": avg_loss, "train_f1": train_f1, "val_f1": val_f1})

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save({
                "model_state"  : model.state_dict(),
                "label_classes": list(le.classes_),
                "val_f1"       : val_f1,
                "epoch"        : epoch + 1
            }, "/kaggle/working/cnn_improved.pth")
            print(f"  saved (val_f1={val_f1:.4f})")

    wandb.finish()
    print(f"Best val F1: {best_val_f1:.4f}")


# ── CRNN model ────────────────────────────────────────────────────────────────

class CRNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1,   32,  3, padding=1), nn.BatchNorm2d(32),  nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32,  64,  3, padding=1), nn.BatchNorm2d(64),  nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64,  128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            # no MaxPool here — we need to keep the time dimension for the GRU
        )
        self.freq_pool = nn.AdaptiveAvgPool2d((1, None))  # collapse frequency axis to 1
        self.gru = nn.GRU(
            input_size=256, hidden_size=128,
            num_layers=2, batch_first=True,
            dropout=0.3,   # dropout between GRU layers
            bidirectional=False,  # music goes forward in time so no need for bidirectional
        )
        self.fc = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        x = self.conv(x)           # (batch, 256, freq, time)
        x = self.freq_pool(x)      # (batch, 256, 1, time)
        x = x.squeeze(2)           # (batch, 256, time)
        x = x.permute(0, 2, 1)    # (batch, time, 256) — GRU wants (batch, seq, features)
        _, hidden = self.gru(x)
        x = hidden[-1]             # take last layer's hidden state
        return self.fc(x)


def train_crnn():
    print("Building dataset...")
    X, y_labels = build_mel_dataset()

    le        = LabelEncoder()
    y_encoded = le.fit_transform(y_labels)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42
    )

    X_train = torch.tensor(X_train).unsqueeze(1).float()
    X_val   = torch.tensor(X_val).unsqueeze(1).float()
    y_train = torch.tensor(y_train).long()
    y_val   = torch.tensor(y_val).long()

    train_loader = DataLoader(MelDataset(X_train, y_train), batch_size=32, shuffle=True)
    val_loader   = DataLoader(MelDataset(X_val,   y_val),   batch_size=32)

    model     = CRNN(num_classes=len(le.classes_)).to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.001, steps_per_epoch=len(train_loader), epochs=20
    )

    wandb.init(project="messy-mashup-genre", name="crnn-gru",
               config={"epochs": 20, "lr": 0.001, "gru_hidden": 128, "gru_layers": 2})

    best_val_f1 = 0.0
    for epoch in range(20):
        model.train()
        train_preds, train_true, train_loss = [], [], 0

        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
            optimizer.zero_grad()
            out  = model(X_b)
            loss = criterion(out, y_b)
            loss.backward()
            optimizer.step()
            scheduler.step()
            train_loss  += loss.item()
            train_preds += torch.argmax(out, 1).cpu().tolist()
            train_true  += y_b.cpu().tolist()

        model.eval()
        val_preds, val_true = [], []
        with torch.no_grad():
            for X_b, y_b in val_loader:
                out = model(X_b.to(DEVICE))
                val_preds += torch.argmax(out, 1).cpu().tolist()
                val_true  += y_b.tolist()

        train_f1 = f1_score(train_true, train_preds, average="macro")
        val_f1   = f1_score(val_true,   val_preds,   average="macro")
        avg_loss = train_loss / len(train_loader)

        print(f"Epoch {epoch+1}/20  loss={avg_loss:.4f}  train_f1={train_f1:.4f}  val_f1={val_f1:.4f}")
        wandb.log({"epoch": epoch+1, "train_loss": avg_loss, "train_f1": train_f1, "val_f1": val_f1})

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save({
                "model_state"  : model.state_dict(),
                "label_classes": list(le.classes_),
                "val_f1"       : val_f1,
                "epoch"        : epoch + 1
            }, "/kaggle/working/crnn.pth")
            print(f"  saved (val_f1={val_f1:.4f})")

    wandb.finish()
    print(f"Best val F1: {best_val_f1:.4f}")


# ── AST fine-tuning ───────────────────────────────────────────────────────────

def load_stems_into_ram():
    # pre-loading everything into RAM so training doesn't wait on disk reads every batch
    loaded = {}
    for genre in GENRES:
        loaded[genre] = []
        genre_path    = os.path.join(DATA_PATH, genre)
        for song in tqdm(os.listdir(genre_path), desc=f"loading {genre}"):
            song_path = os.path.join(genre_path, song)
            if not all(os.path.exists(os.path.join(song_path, s)) for s in STEMS):
                continue
            stems = {}
            for stem in STEMS:
                stems[stem] = load_audio(os.path.join(song_path, stem), SR_AST)
            loaded[genre].append(stems)
    return loaded


def load_noise_into_ram():
    cache = []
    for f in tqdm(os.listdir(NOISE_DIR), desc="loading noise"):
        if not f.endswith(".wav"): continue
        try:
            cache.append(load_audio(os.path.join(NOISE_DIR, f), SR_AST))
        except:
            continue
    print(f"loaded {len(cache)} noise files")
    return cache


def make_mashup(song_list, noise_cache):
    # mix stems from different songs of the same genre — this is exactly how the test set was built
    mixed = None
    for stem in STEMS:
        if random.random() < 0.15 and mixed is not None:
            continue  # randomly drop a stem to make model more robust
        song  = random.choice(song_list)
        audio = song[stem].copy()
        audio = random_crop(audio)
        if random.random() < 0.20:
            # tempo stretch — test set has tempo-adjusted audio
            rate  = random.uniform(0.85, 1.15)
            import librosa
            audio = librosa.effects.time_stretch(audio, rate=rate)
        audio = audio * random.uniform(0.4, 1.6)  # random gain per stem
        mixed = audio if mixed is None else mixed + audio

    if mixed is None:
        mixed = np.zeros(CLIP_SAMPLES, dtype=np.float32)

    # add ESC-50 noise — test set has this noise baked in
    if random.random() < 0.85 and len(noise_cache) > 0:
        noise = random_crop(random.choice(noise_cache))
        level = random.uniform(0.02, 0.25)
        mixed = mixed + level * noise

    return normalize(mixed)


class ASTDataset(torch.utils.data.Dataset):
    def __init__(self, songs_by_genre, noise_cache, feature_extractor, total=6000):
        self.songs_by_genre    = songs_by_genre
        self.noise_cache       = noise_cache
        self.feature_extractor = feature_extractor
        self.total             = total

    def __len__(self):
        return self.total

    def __getitem__(self, idx):
        while True:
            try:
                genre = random.choice(GENRES)
                mixed = make_mashup(self.songs_by_genre[genre], self.noise_cache)
                return {
                    "input_values": to_ast_input(mixed, self.feature_extractor),
                    "label"       : torch.tensor(genre_to_index[genre], dtype=torch.long),
                }
            except:
                continue


class ASTValDataset(torch.utils.data.Dataset):
    def __init__(self, songs_by_genre, feature_extractor):
        self.entries           = [(g, s) for g in GENRES for s in songs_by_genre[g]]
        self.feature_extractor = feature_extractor

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        genre, stems = self.entries[idx]
        mix = None
        for stem in STEMS:
            audio = center_crop(stems[stem].copy())
            mix   = audio if mix is None else mix + audio
        return {
            "input_values": to_ast_input(normalize(mix), self.feature_extractor),
            "label"       : torch.tensor(genre_to_index[genre], dtype=torch.long),
        }


def train_ast():
    from transformers import ASTForAudioClassification, get_cosine_schedule_with_warmup
    from torchmetrics.classification import MulticlassF1Score
    from torch.cuda.amp import GradScaler, autocast

    feature_extractor = get_feature_extractor()

    # split 85% train 15% val per genre
    all_stems = load_stems_into_ram()
    noise     = load_noise_into_ram()

    train_songs, val_songs = {}, {}
    for genre, song_list in all_stems.items():
        random.shuffle(song_list)
        n = int(len(song_list) * 0.85)
        train_songs[genre] = song_list[:n]
        val_songs[genre]   = song_list[n:]

    train_loader = DataLoader(
        ASTDataset(train_songs, noise, feature_extractor, total=6000),
        batch_size=8, shuffle=True, num_workers=4, pin_memory=True
    )
    val_loader = DataLoader(
        ASTValDataset(val_songs, feature_extractor),
        batch_size=8, shuffle=False, num_workers=4, pin_memory=True
    )

    model = ASTForAudioClassification.from_pretrained(
        "MIT/ast-finetuned-audioset-10-10-0.4593",
        num_labels=10,
        id2label=index_to_genre,
        label2id=genre_to_index,
        ignore_mismatched_sizes=True,  # needed because original model has 527 classes, we want 10
    ).to(DEVICE)

    loss_fn   = nn.CrossEntropyLoss(label_smoothing=0.15)
    f1_metric = MulticlassF1Score(num_classes=10, average="macro").to(DEVICE)
    scaler    = GradScaler()  # mixed precision — speeds up training on GPU

    wandb.init(project="messy-mashup-genre", name="ast-model-2",
               config={"epochs_p1": 3, "epochs_p2": 6, "lr_p1": 3e-4, "lr_p2": 1e-5})

    # phase 1 — freeze the whole backbone, only train the new classification head
    # reason: if we train the full model from the start, the random head sends bad gradients
    # and destroys the pretrained weights (catastrophic forgetting)
    for p in model.base_model.parameters():
        p.requires_grad = False

    optimizer1 = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=3e-4, weight_decay=0.01
    )
    total_steps1 = (len(train_loader) // 2) * 3
    scheduler1   = get_cosine_schedule_with_warmup(optimizer1, total_steps1 // 10, total_steps1)

    best_val_f1 = 0.0
    for epoch in range(3):
        model.train()
        f1_metric.reset()
        optimizer1.zero_grad()

        for step, batch in enumerate(tqdm(train_loader, desc=f"P1 epoch {epoch+1}")):
            x = batch["input_values"].to(DEVICE)
            y = batch["label"].to(DEVICE)
            with autocast():
                logits = model(input_values=x).logits
                loss   = loss_fn(logits, y) / 2  # divide by grad_accum steps
            scaler.scale(loss).backward()
            if (step + 1) % 2 == 0:
                scaler.unscale_(optimizer1)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer1)
                scaler.update()
                scheduler1.step()
                optimizer1.zero_grad()
            f1_metric.update(logits.argmax(dim=1), y)

        train_f1 = f1_metric.compute().item()

        model.eval()
        f1_metric.reset()
        with torch.no_grad():
            for batch in val_loader:
                x = batch["input_values"].to(DEVICE)
                y = batch["label"].to(DEVICE)
                logits = model(input_values=x).logits
                f1_metric.update(logits.argmax(dim=1), y)
        val_f1 = f1_metric.compute().item()

        print(f"P1 Epoch {epoch+1}/3  train_f1={train_f1:.4f}  val_f1={val_f1:.4f}")
        wandb.log({"phase": 1, "epoch": epoch+1, "train_f1": train_f1, "val_f1": val_f1})

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), "/kaggle/working/ast_phase1.pth")
            print(f"  saved phase 1 (val_f1={val_f1:.4f})")

    print(f"Phase 1 done — best val F1: {best_val_f1:.4f}")

    # phase 2 — unfreeze everything and fine-tune the full model at a much lower lr
    # we give the head a 10x higher lr because it still needs more adjustment than the backbone
    model.load_state_dict(torch.load("/kaggle/working/ast_phase1.pth"))
    for p in model.parameters():
        p.requires_grad = True

    optimizer2 = torch.optim.AdamW([
        {"params": model.base_model.parameters(), "lr": 1e-5},
        {"params": model.classifier.parameters(), "lr": 1e-4},  # head gets 10x higher lr
    ], weight_decay=0.01)
    total_steps2 = (len(train_loader) // 2) * 6
    scheduler2   = get_cosine_schedule_with_warmup(optimizer2, total_steps2 // 10, total_steps2)

    best_val_f1 = 0.0
    for epoch in range(6):
        model.train()
        f1_metric.reset()
        optimizer2.zero_grad()

        for step, batch in enumerate(tqdm(train_loader, desc=f"P2 epoch {epoch+1}")):
            x = batch["input_values"].to(DEVICE)
            y = batch["label"].to(DEVICE)
            with autocast():
                logits = model(input_values=x).logits
                loss   = loss_fn(logits, y) / 2
            scaler.scale(loss).backward()
            if (step + 1) % 2 == 0:
                scaler.unscale_(optimizer2)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer2)
                scaler.update()
                scheduler2.step()
                optimizer2.zero_grad()
            f1_metric.update(logits.argmax(dim=1), y)

        train_f1 = f1_metric.compute().item()

        model.eval()
        f1_metric.reset()
        with torch.no_grad():
            for batch in val_loader:
                x = batch["input_values"].to(DEVICE)
                y = batch["label"].to(DEVICE)
                logits = model(input_values=x).logits
                f1_metric.update(logits.argmax(dim=1), y)
        val_f1 = f1_metric.compute().item()

        print(f"P2 Epoch {epoch+1}/6  train_f1={train_f1:.4f}  val_f1={val_f1:.4f}")
        wandb.log({"phase": 2, "epoch": epoch+1, "train_f1": train_f1, "val_f1": val_f1})

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save({
                "model_state": model.state_dict(),
                "val_f1"     : val_f1,
                "epoch"      : epoch + 1,
            }, "/kaggle/working/ast_model_2.pth")
            print(f"  saved phase 2 (val_f1={val_f1:.4f})")

    wandb.finish()
    print(f"Phase 2 done — best val F1: {best_val_f1:.4f}")


# run whichever you need
if __name__ == "__main__":
    # train_cnn()
    # train_crnn()
    train_ast()
