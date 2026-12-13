import sys
import argparse
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.append(str(CURRENT_DIR))

from dataset import ForgeryDataset
from model import UNet


class WeightedBCEDiceLoss(nn.Module):
    def __init__(self, pos_weight=1.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))

    def forward(self, preds, targets):
        self.bce.pos_weight = self.bce.pos_weight.to(preds.device)
        bce_loss = self.bce(preds, targets)
        probs = torch.sigmoid(preds)
        smooth = 1.0
        intersection = (probs * targets).sum()
        dice = (2.0 * intersection + smooth) / (
            probs.sum() + targets.sum() + smooth
        )
        return bce_loss + (1.0 - dice)


def get_experiment_config(use_ela: bool, use_highpass: bool):
    if use_ela and use_highpass:
        return "Exp 4 (RGB + ELA + High-Pass)", 5, "best_unet_ela_hp.pth"
    elif use_ela and not use_highpass:
        return "Exp 3 (RGB + ELA)", 4, "best_unet_ela.pth"
    elif (not use_ela) and use_highpass:
        return "Exp (RGB + High-Pass)", 4, "best_unet_hp.pth"
    else:
        return "Exp 1 (RGB Baseline)", 3, "best_unet.pth"


def train_model(use_ela=True, use_highpass=False, epochs=30, batch_size=16, lr=1e-3, img_size=256):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp_name, in_channels, ckpt_name = get_experiment_config(use_ela, use_highpass)

    print(f"🚀 جاري تدريب {exp_name} [in_channels={in_channels}, size={img_size}] على: {device}")

    splits_dir = PROJECT_ROOT / "Data" / "splits"
    train_dataset = ForgeryDataset(
        splits_dir / "train.csv",
        img_size=img_size,
        is_train=True,
        use_ela=use_ela,
        use_highpass=use_highpass,
    )
    val_dataset = ForgeryDataset(
        splits_dir / "val.csv",
        img_size=img_size,
        is_train=False,
        use_ela=use_ela,
        use_highpass=use_highpass,
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = UNet(in_channels=in_channels, out_channels=1).to(device)
    criterion = WeightedBCEDiceLoss(pos_weight=1.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)

    ckpt_dir = PROJECT_ROOT / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = ckpt_dir / ckpt_name

    best_val_loss = float("inf")

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for imgs, masks in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                outputs = model(imgs)
                val_loss += criterion(outputs, masks).item()

        val_loss /= len(val_loader)
        scheduler.step(val_loss)
        print(f"Epoch [{epoch+1}/{epochs}] -> Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_ckpt_path)
            print(f"💾 تم حفظ أفضل نسخة: {best_ckpt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-ela", action="store_true", help="تعطيل قناة ELA")
    parser.add_argument("--highpass", action="store_true", help="تفعيل قناة High-Pass / Edge كقناة خامسة")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--img-size", type=int, default=256)
    args = parser.parse_args()

    train_model(
        use_ela=not args.no_ela,
        use_highpass=args.highpass,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        img_size=args.img_size,
    )
