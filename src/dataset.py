import io
import os
import cv2
import torch
import numpy as np
import pandas as pd
from PIL import Image, ImageChops
from torch.utils.data import Dataset


def compute_ela(img_rgb, quality=90, scale=15.0):
    pil_img = Image.fromarray(img_rgb)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    resaved = Image.open(buf)
    diff = np.asarray(ImageChops.difference(pil_img, resaved), dtype=np.float32)
    ela_gray = np.mean(diff, axis=-1) * scale
    return np.clip(ela_gray / 255.0, 0.0, 1.0).astype(np.float32)


def compute_high_pass(img_rgb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    low_pass = cv2.GaussianBlur(gray, (5, 5), sigmaX=1.2)
    hp_residual = np.abs(gray - low_pass)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)

    combined_hp = 0.6 * hp_residual + 0.4 * grad_mag
    p99 = float(np.percentile(combined_hp, 99))
    if p99 > 1e-6:
        combined_hp = combined_hp / p99
    else:
        combined_hp = np.zeros_like(combined_hp, dtype=np.float32)

    return np.clip(combined_hp, 0.0, 1.0).astype(np.float32)


class ForgeryDataset(Dataset):
    def __init__(self, csv_path, img_size=256, is_train=True, use_ela=True, use_highpass=False):
        self.df = pd.read_csv(csv_path)
        self.img_size = img_size
        self.is_train = is_train
        self.use_ela = use_ela
        self.use_highpass = use_highpass

    def __len__(self):
        return len(self.df)

    def _resolve_path(self, p):
        if os.path.exists(p):
            return p
        p_norm = str(p).replace("\\", "/")
        if "CASIA2/" in p_norm:
            alt = "/content/CASIA2/" + p_norm.split("CASIA2/")[-1]
            if os.path.exists(alt):
                return alt
        return p

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = self._resolve_path(row["image_path"])

        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"تعذر قراءة الصورة: {img_path}")
        img_full = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # حساب الخرائط الجنائية على الصورة الأصلية قبل التصغير للحفاظ على بلوكات JPEG
        ela_full = compute_ela(img_full) if self.use_ela else None
        hp_full = compute_high_pass(img_full) if self.use_highpass else None

        img_resized = cv2.resize(img_full, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)

        if str(row["mask_path"]).strip().upper() == "NONE":
            mask = np.zeros((self.img_size, self.img_size), dtype=np.float32)
        else:
            mask_path = self._resolve_path(row["mask_path"])
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise FileNotFoundError(f"تعذر قراءة الماسك: {mask_path}")
            mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
            mask = (mask > 127).astype(np.float32)

        channels = [img_resized.astype(np.float32) / 255.0]
        if self.use_ela:
            ela_resized = cv2.resize(ela_full, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
            channels.append(np.expand_dims(ela_resized, axis=-1))
        if self.use_highpass:
            hp_resized = cv2.resize(hp_full, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
            channels.append(np.expand_dims(hp_resized, axis=-1))

        combined = np.concatenate(channels, axis=-1)

        if self.is_train:
            if np.random.rand() > 0.5:
                combined = np.fliplr(combined).copy()
                mask = np.fliplr(mask).copy()
            if np.random.rand() > 0.5:
                combined = np.flipud(combined).copy()
                mask = np.flipud(mask).copy()

        combined = np.transpose(combined, (2, 0, 1))
        mask = np.expand_dims(mask, axis=0)

        return torch.tensor(combined, dtype=torch.float32), torch.tensor(mask, dtype=torch.float32)
