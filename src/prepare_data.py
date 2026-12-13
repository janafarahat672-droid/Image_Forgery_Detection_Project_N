import os
import glob
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

MAX_SAMPLES_PER_CLASS = 600

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent


def find_casia_folders(root_dir):
    tp_dir, gt_dir, au_dir = None, None, None
    for dirpath, dirnames, _ in os.walk(root_dir):
        if "Tp" in dirnames:
            tp_dir = os.path.join(dirpath, "Tp")
        if "Au" in dirnames:
            au_dir = os.path.join(dirpath, "Au")
        for d in dirnames:
            if "Groundtruth" in d or "groundtruth" in d:
                gt_dir = os.path.join(dirpath, d)
    return tp_dir, gt_dir, au_dir


def resolve_data_root():
    candidates = [
        PROJECT_ROOT / "Data",
        PROJECT_ROOT / "data",
        PROJECT_ROOT / "CASIA2",
        PROJECT_ROOT.parent / "CASIA2",
        PROJECT_ROOT.parent / "Data",
    ]
    for path in candidates:
        if path.exists():
            tp, gt, au = find_casia_folders(path)
            if tp and gt and au:
                return path
    return PROJECT_ROOT / "Data"


def build_dataset_csv():
    data_root = resolve_data_root()
    TP_DIR, GT_DIR, AU_DIR = find_casia_folders(data_root)

    print("فولدر البحث:", data_root)
    print("المسارات المكتشفة:")
    print("TP:", TP_DIR)
    print("GT:", GT_DIR)
    print("AU:", AU_DIR)

    if not (TP_DIR and GT_DIR and AU_DIR):
        print("❌ لم يتم العثور على الفولدرات (Tp, Au, Groundtruth)! تأكدي من مسار CASIA2.")
        return

    records = []

    # 1. تجميع الصور المزورة وربطها بالماسك
    tp_images = sorted(glob.glob(os.path.join(TP_DIR, "*.*")))
    for img_path in tp_images:
        if len(records) >= MAX_SAMPLES_PER_CLASS:
            break
        filename = os.path.basename(img_path)
        name_without_ext = os.path.splitext(filename)[0]

        possible_masks = [
            os.path.join(GT_DIR, f"{name_without_ext}_gt.png"),
            os.path.join(GT_DIR, f"{name_without_ext}.png"),
            os.path.join(GT_DIR, f"{name_without_ext}_gt.jpg"),
        ]
        mask_path = next((m for m in possible_masks if os.path.exists(m)), None)

        if mask_path:
            records.append({
                "image_path": os.path.abspath(img_path),
                "mask_path": os.path.abspath(mask_path),
                "label": 1,
            })

    # 2. تجميع الصور السليمة
    au_images = sorted(glob.glob(os.path.join(AU_DIR, "*.*")))[: len(records)]
    for img_path in au_images:
        records.append({
            "image_path": os.path.abspath(img_path),
            "mask_path": "NONE",
            "label": 0,
        })

    if len(records) == 0:
        print("❌ الفولدرات موجودة بس مفيش تطابق في أسماء الصور والماسك!")
        return

    df = pd.DataFrame(records)
    print(f"\n✅ إجمالي الصور الجاهزة: {len(df)}")
    print(f"عدد الصور المزورة: {len(df[df['label'] == 1])}")
    print(f"عدد الصور السليمة: {len(df[df['label'] == 0])}")

    # 3. تقسيم الداتا
    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=42, stratify=df["label"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=42, stratify=temp_df["label"]
    )

    splits_dir = PROJECT_ROOT / "Data" / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(splits_dir / "train.csv", index=False)
    val_df.to_csv(splits_dir / "val.csv", index=False)
    test_df.to_csv(splits_dir / "test.csv", index=False)
    print(f"✅ تم حفظ ملفات التقسيم في: {splits_dir}")


if __name__ == "__main__":
    build_dataset_csv()