import os
import random
import numpy as np
import librosa
import torch

GENRES = ["blues", "classical", "country", "disco", "hiphop",
          "jazz", "metal", "pop", "reggae", "rock"]
STEMS  = ["drums.wav", "bass.wav", "vocals.wav", "other.wav"]

index_to_genre = {i: g for i, g in enumerate(GENRES)}
genre_to_index = {g: i for i, g in enumerate(GENRES)}

SR_CNN       = 22050
SR_AST       = 16000  # AST was pretrained at 16k so have to match that
CLIP_SAMPLES = SR_AST * 20

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_audio(path, sr):
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y.astype(np.float32)


def normalize(y):
    # small epsilon so we don't divide by zero on silent files
    return y / (np.max(np.abs(y)) + 1e-6)


def random_crop(y, length=CLIP_SAMPLES):
    if len(y) >= length:
        start = random.randint(0, len(y) - length)
        return y[start:start + length]
    return np.pad(y, (0, length - len(y)))


def center_crop(y, length=CLIP_SAMPLES):
    if len(y) >= length:
        start = (len(y) - length) // 2
        return y[start:start + length]
    return np.pad(y, (0, length - len(y)))


def crop_at(y, position="start", length=CLIP_SAMPLES):
    if len(y) < length:
        return np.pad(y, (0, length - len(y)))
    if position == "start": return y[:length]
    if position == "end":   return y[-length:]
    return center_crop(y, length)


def audio_to_mel(y, sr):
    mel    = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    return mel_db


def pad_or_trim(mel, max_len=640):
    if mel.shape[1] > max_len:
        return mel[:, :max_len]
    return np.pad(mel, ((0, 0), (0, max_len - mel.shape[1])))


def get_feature_extractor():
    from transformers import ASTFeatureExtractor
    # this specific checkpoint was pretrained on AudioSet (2M+ clips) so it works great for audio classification
    return ASTFeatureExtractor.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593")


def to_ast_input(waveform, feature_extractor):
    x = feature_extractor(waveform, sampling_rate=SR_AST, return_tensors="pt")
    return x["input_values"].squeeze(0)
