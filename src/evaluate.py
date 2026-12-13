import sys
from pathlib import Path

import cv2
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    precision_score,
    recall_score,
    f1_score,
)

# =========================================================
# PATHS AND IMPORTS
# =========================================================

CURRENT_DIR = Path(__file__).resolve().parent

if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

# Support both possible project file names
try:
    from dataset import ForgeryDataset
except ModuleNotFoundError:
    from test_dataset_loader import ForgeryDataset

try:
    from model import UNet
except ModuleNotFoundError:
    from unet_model import UNet

from localization import (
    clean_mask_morphology,
    analyze_tampered_regions,
    draw_bounding_boxes,
)

from copymove import detect_copymove_self_similarity


# Find the project root automatically
PROJECT_ROOT = None

for folder in [CURRENT_DIR, *CURRENT_DIR.parents]:
    if (
        (folder / "Data" / "splits" / "test.csv").exists()
        and (folder / "checkpoints").exists()
    ):
        PROJECT_ROOT = folder
        break

if PROJECT_ROOT is None:
    PROJECT_ROOT = CURRENT_DIR


# =========================================================
# CONFIGURATION
# =========================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

IMAGE_SIZE = 256
BATCH_SIZE = 8

TEST_CSV = PROJECT_ROOT / "Data" / "splits" / "test.csv"
VAL_CSV = (
    PROJECT_ROOT / "Data" / "splits" / "validation.csv"
    if (PROJECT_ROOT / "Data" / "splits" / "validation.csv").exists()
    else PROJECT_ROOT / "Data" / "splits" / "val.csv"
)

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# CHECKPOINT LOADING
# =========================================================

def load_model_checkpoint(model, checkpoint_path):

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]

    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]

    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.eval()

    return model


# =========================================================
# COLLECT PIXEL SCORES
# =========================================================

def collect_scores_and_targets(model, loader, device):

    model.eval()

    all_probs = []
    all_targets = []

    with torch.no_grad():

        for imgs, masks in loader:

            imgs = imgs.to(device)

            logits = model(imgs)

            probs = torch.sigmoid(logits).cpu().numpy()
            targets = masks.cpu().numpy()

            for prob, target in zip(probs, targets):

                all_probs.append(
                    prob.squeeze().flatten()
                )

                all_targets.append(
                    (target.squeeze().flatten() > 0.5).astype(int)
                )

    if not all_probs:
        raise ValueError("Dataset is empty!")

    y_scores = np.concatenate(all_probs)
    y_true = np.concatenate(all_targets)

    return y_scores, y_true


# =========================================================
# FIND OPTIMAL THRESHOLD USING VALIDATION SET
# =========================================================

def find_optimal_threshold(y_true, y_scores):

    if len(np.unique(y_true)) < 2:
        print("Warning: Validation set contains only one class.")
        return 0.5

    fpr, tpr, thresholds = roc_curve(
        y_true,
        y_scores
    )

    j_scores = tpr - fpr

    valid_indices = np.where(np.isfinite(thresholds))[0]

    if len(valid_indices) == 0:
        return 0.5

    best_idx = valid_indices[
        np.argmax(j_scores[valid_indices])
    ]

    best_threshold = float(thresholds[best_idx])

    return float(np.clip(best_threshold, 0.01, 0.99))


# =========================================================
# COMPUTE METRICS
# =========================================================

def compute_metrics_from_scores(
    y_scores,
    y_true,
    probs_2d_list,
    targets_2d_list,
    threshold=0.5,
    apply_morphology=False
):

    ious = []
    all_preds_bin = []

    for p_2d, t_2d in zip(
        probs_2d_list,
        targets_2d_list
    ):

        pred_bin = (
            p_2d > threshold
        ).astype(np.float32)

        if apply_morphology:

            pred_bin = clean_mask_morphology(
                pred_bin,
                kernel_size=3
            ).astype(np.float32)

        all_preds_bin.append(
            pred_bin.flatten()
        )

        # Calculate foreground IoU only
        # for images containing actual forgery

        if t_2d.sum() > 0:

            intersection = np.logical_and(
                pred_bin > 0,
                t_2d > 0.5
            ).sum()

            union = np.logical_or(
                pred_bin > 0,
                t_2d > 0.5
            ).sum()

            ious.append(
                intersection / (union + 1e-6)
            )

    y_pred = np.concatenate(
        all_preds_bin
    ).astype(int)

    auc_value = (
        float(roc_auc_score(y_true, y_scores))
        if len(np.unique(y_true)) == 2
        else float("nan")
    )

    return {

        "IoU": float(np.mean(ious)) if ious else float("nan"),

        "F1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "Precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "Recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "AUC": auc_value,

        "Pixel_Acc": float(
            np.mean(y_true == y_pred)
        ),
    }


# =========================================================
# FULL MODEL EVALUATION
# =========================================================

def evaluate_model_full(
    model,
    loader,
    device,
    threshold=0.5,
    apply_morphology=False
):

    model.eval()

    probs_2d_list = []
    targets_2d_list = []

    with torch.no_grad():

        for imgs, masks in loader:

            imgs = imgs.to(device)

            probs = torch.sigmoid(
                model(imgs)
            ).cpu().numpy()

            targets = masks.cpu().numpy()

            for prob, target in zip(probs, targets):

                probs_2d_list.append(
                    prob.squeeze()
                )

                targets_2d_list.append(
                    target.squeeze()
                )

    if not probs_2d_list:
        raise ValueError("Evaluation dataset is empty!")

    y_scores = np.concatenate([
        p.flatten() for p in probs_2d_list
    ])

    y_true = np.concatenate([
        (t.flatten() > 0.5).astype(int)
        for t in targets_2d_list
    ])

    metrics = compute_metrics_from_scores(
        y_scores,
        y_true,
        probs_2d_list,
        targets_2d_list,
        threshold=threshold,
        apply_morphology=apply_morphology
    )

    return metrics, y_scores, y_true


# =========================================================
# ROC CURVES
# =========================================================

def plot_roc_curves(roc_entries, save_path):

    plt.figure(figsize=(7.5, 6))

    for item in roc_entries:

        if len(np.unique(item["y_true"])) < 2:
            continue

        fpr, tpr, _ = roc_curve(
            item["y_true"],
            item["y_scores"]
        )

        auc_val = roc_auc_score(
            item["y_true"],
            item["y_scores"]
        )

        plt.plot(
            fpr,
            tpr,
            label=f"{item['label']} (AUC = {auc_val:.4f})",
            color=item.get("color"),
            linestyle=item.get("linestyle", "-"),
            linewidth=2
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random Classifier"
    )

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")

    plt.title(
        "ROC Curves Comparison - Image Forgery Segmentation"
    )

    plt.legend(loc="lower right")
    plt.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()


# =========================================================
# VISUALIZATION
# =========================================================

def save_comparison_figure(
    img_tensor,
    mask_tensor,
    model,
    device,
    save_path,
    sample_name,
    threshold=0.5
):

    model.eval()

    with torch.no_grad():

        prob_map = torch.sigmoid(
            model(
                img_tensor.unsqueeze(0).to(device)
            )
        ).squeeze().cpu().numpy()

    orig_img = np.clip(
        np.transpose(
            img_tensor[:3].numpy(),
            (1, 2, 0)
        ),
        0.0,
        1.0
    )

    ela_img = np.clip(
        img_tensor[3].numpy(),
        0.0,
        1.0
    ) if img_tensor.shape[0] >= 4 else np.zeros_like(prob_map)

    hp_img = np.clip(
        img_tensor[4].numpy(),
        0.0,
        1.0
    ) if img_tensor.shape[0] >= 5 else np.zeros_like(prob_map)

    gt_mask = np.clip(
        mask_tensor.squeeze().numpy(),
        0.0,
        1.0
    )

    raw_mask = (
        prob_map > threshold
    ).astype(np.float32)

    cleaned_mask = clean_mask_morphology(
        raw_mask,
        kernel_size=3
    )

    regions, summary = analyze_tampered_regions(
        cleaned_mask,
        prob_map=prob_map,
        min_area=12
    )

    bbox_img = (
        draw_bounding_boxes(orig_img, regions) / 255.0
    )

    cm_result = detect_copymove_self_similarity(
        orig_img
    )

    cm_vis = (
        cm_result["vis_image"].astype(np.float32) / 255.0
    )

    heatmap_color = (
        cv2.cvtColor(
            cv2.applyColorMap(
                np.uint8(
                    255 * np.clip(prob_map, 0.0, 1.0)
                ),
                cv2.COLORMAP_JET
            ),
            cv2.COLOR_BGR2RGB
        ) / 255.0
    )

    overlay = np.clip(
        0.6 * orig_img + 0.4 * heatmap_color,
        0.0,
        1.0
    )

    fig, axes = plt.subplots(
        1,
        10,
        figsize=(28, 3.5)
    )

    titles = [
        "Original",
        "ELA Map",
        "High-Pass",
        "Ground Truth",
        "Raw Mask",
        "Cleaned Mask",
        "BBox Regions",
        "Copy-Move",
        "Heatmap",
        "Overlay"
    ]

    images = [
        orig_img,
        ela_img,
        hp_img,
        gt_mask,
        raw_mask,
        cleaned_mask,
        bbox_img,
        cm_vis,
        heatmap_color,
        overlay
    ]

    for ax, title, im in zip(
        axes,
        titles,
        images
    ):

        ax.imshow(
            im,
            cmap="gray" if len(im.shape) == 2 else None,
            vmin=0,
            vmax=1
        )

        ax.set_title(title, fontsize=8.5)
        ax.axis("off")

    fig.suptitle(
        f"{sample_name} | "
        f"Regions: {summary['total_regions']} | "
        f"Tampered Area: {summary['total_tampered_pct']}% | "
        f"CM Matches: {cm_result['num_matches']}",
        fontsize=10
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

    rows = []

    for r in regions:

        x, y, w, h = r["bbox"]

        rows.append({

            "sample": sample_name,
            "region_id": r["region_id"],
            "x": x,
            "y": y,
            "width": w,
            "height": h,
            "area_px": r["area_px"],
            "area_pct": r["area_pct"],
            "mean_conf": r.get("mean_conf"),
            "max_conf": r.get("max_conf"),
            "total_tampered_pct": summary["total_tampered_pct"],
            "cm_matches": cm_result["num_matches"],
            "cm_score": cm_result["similarity_score"]

        })

    mean_region_conf = (
        round(float(np.mean([r["mean_conf"] for r in regions if r.get("mean_conf") is not None])), 4)
        if any(r.get("mean_conf") is not None for r in regions)
        else 0.0
    )
    max_region_conf = (
        round(float(np.max([r["max_conf"] for r in regions if r.get("max_conf") is not None])), 4)
        if any(r.get("max_conf") is not None for r in regions)
        else 0.0
    )

    image_summary_row = {
        "sample": sample_name,
        "has_gt_forgery": bool(mask_tensor.sum().item() > 0),
        "threshold_used": round(float(threshold), 4),
        "total_regions": int(summary["total_regions"]),
        "total_tampered_px": int(summary["total_tampered_px"]),
        "total_tampered_pct": float(summary["total_tampered_pct"]),
        "is_tampered_pred": bool(summary["is_tampered"]),
        "prob_max": round(float(prob_map.max()), 4),
        "mean_region_conf": mean_region_conf,
        "max_region_conf": max_region_conf,
        "cm_matches": int(cm_result["num_matches"]),
        "cm_score": float(cm_result["similarity_score"]),
    }

    return rows, summary, cm_result, image_summary_row


# =========================================================
# SAVE EXCEL AND CSV
# =========================================================

def save_report(df, filename):

    csv_path = RESULTS_DIR / f"{filename}.csv"

    df.to_csv(
        csv_path,
        index=False
    )

    print(f"CSV saved: {csv_path}")

    try:

        excel_path = RESULTS_DIR / f"{filename}.xlsx"

        df.to_excel(
            excel_path,
            index=False
        )

        print(f"Excel saved: {excel_path}")

    except ImportError:

        print(
            "Excel export skipped. "
            "Install openpyxl using: pip install openpyxl"
        )


# =========================================================
# MAIN EVALUATION
# =========================================================

def evaluate_all():

    print("=" * 60)
    print("IMAGE FORGERY DETECTION - MODEL EVALUATION")
    print("=" * 60)

    print(f"Device: {DEVICE}")
    print(f"Project: {PROJECT_ROOT}")

    if not TEST_CSV.exists():
        raise FileNotFoundError(
            f"Test CSV not found: {TEST_CSV}"
        )

    if not VAL_CSV.exists():
        raise FileNotFoundError(
            f"Validation CSV not found: {VAL_CSV}"
        )

    # -----------------------------------------------------
    # DATASETS
    # -----------------------------------------------------

    val_rgb = ForgeryDataset(
        VAL_CSV,
        img_size=IMAGE_SIZE,
        is_train=False,
        use_ela=False,
        use_highpass=False
    )

    test_rgb = ForgeryDataset(
        TEST_CSV,
        img_size=IMAGE_SIZE,
        is_train=False,
        use_ela=False,
        use_highpass=False
    )

    val_ela = ForgeryDataset(
        VAL_CSV,
        img_size=IMAGE_SIZE,
        is_train=False,
        use_ela=True,
        use_highpass=False
    )

    test_ela = ForgeryDataset(
        TEST_CSV,
        img_size=IMAGE_SIZE,
        is_train=False,
        use_ela=True,
        use_highpass=False
    )

    test_hp = ForgeryDataset(
        TEST_CSV,
        img_size=IMAGE_SIZE,
        is_train=False,
        use_ela=True,
        use_highpass=True
    )

    loader_val_rgb = DataLoader(
        val_rgb,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    loader_test_rgb = DataLoader(
        test_rgb,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    loader_val_ela = DataLoader(
        val_ela,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    loader_test_ela = DataLoader(
        test_ela,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # -----------------------------------------------------
    # EXPERIMENT 1: RGB BASELINE
    # -----------------------------------------------------

    print("\n[1] Loading RGB Baseline...")

    model_rgb = UNet(
        in_channels=3,
        out_channels=1
    ).to(DEVICE)

    load_model_checkpoint(
        model_rgb,
        CHECKPOINT_DIR / "best_unet.pth"
    )

    val_scores_rgb, val_true_rgb = collect_scores_and_targets(
        model_rgb,
        loader_val_rgb,
        DEVICE
    )

    threshold_rgb = find_optimal_threshold(
        val_true_rgb,
        val_scores_rgb
    )

    metrics_rgb, scores_rgb, true_rgb = evaluate_model_full(
        model_rgb,
        loader_test_rgb,
        DEVICE,
        threshold=threshold_rgb
    )

    print(f"RGB Threshold: {threshold_rgb:.4f}")

    # -----------------------------------------------------
    # EXPERIMENT 3: RGB + ELA
    # -----------------------------------------------------

    print("\n[2] Loading RGB + ELA...")

    model_ela = UNet(
        in_channels=4,
        out_channels=1
    ).to(DEVICE)

    load_model_checkpoint(
        model_ela,
        CHECKPOINT_DIR / "best_unet_ela.pth"
    )

    val_scores_ela, val_true_ela = collect_scores_and_targets(
        model_ela,
        loader_val_ela,
        DEVICE
    )

    threshold_ela = find_optimal_threshold(
        val_true_ela,
        val_scores_ela
    )

    metrics_ela_raw, scores_ela, true_ela = evaluate_model_full(
        model_ela,
        loader_test_ela,
        DEVICE,
        threshold=threshold_ela,
        apply_morphology=False
    )

    metrics_ela_clean, _, _ = evaluate_model_full(
        model_ela,
        loader_test_ela,
        DEVICE,
        threshold=threshold_ela,
        apply_morphology=True
    )

    print(f"ELA Threshold: {threshold_ela:.4f}")

    # -----------------------------------------------------
    # EXPERIMENT 4: RGB + ELA + HIGH-PASS
    # -----------------------------------------------------

    print("\n[3] Checking High-Pass model...")

    ckpt_hp = CHECKPOINT_DIR / "best_unet_ela_hp.pth"

    has_hp = ckpt_hp.exists()

    model_hp = None
    metrics_hp_raw = None
    metrics_hp_clean = None
    scores_hp = None
    true_hp = None
    threshold_hp = None

    if has_hp:

        val_hp = ForgeryDataset(
            VAL_CSV,
            img_size=IMAGE_SIZE,
            is_train=False,
            use_ela=True,
            use_highpass=True
        )

        loader_val_hp = DataLoader(
            val_hp,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0
        )

        loader_test_hp = DataLoader(
            test_hp,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0
        )

        model_hp = UNet(
            in_channels=5,
            out_channels=1
        ).to(DEVICE)

        load_model_checkpoint(
            model_hp,
            ckpt_hp
        )

        val_scores_hp, val_true_hp = collect_scores_and_targets(
            model_hp,
            loader_val_hp,
            DEVICE
        )

        threshold_hp = find_optimal_threshold(
            val_true_hp,
            val_scores_hp
        )

        metrics_hp_raw, scores_hp, true_hp = evaluate_model_full(
            model_hp,
            loader_test_hp,
            DEVICE,
            threshold=threshold_hp,
            apply_morphology=False
        )

        metrics_hp_clean, _, _ = evaluate_model_full(
            model_hp,
            loader_test_hp,
            DEVICE,
            threshold=threshold_hp,
            apply_morphology=True
        )

        print(f"High-Pass Threshold: {threshold_hp:.4f}")

    else:

        print("High-Pass checkpoint not found. Skipping Exp 4.")

    # -----------------------------------------------------
    # THRESHOLDS REPORT
    # -----------------------------------------------------

    threshold_rows = [
        {
            "Experiment": "Exp1_RGB_Baseline",
            "Threshold_Source": "Validation_Youden_J",
            "Optimal_Threshold": round(float(threshold_rgb), 4),
            "Test_AUC": round(float(metrics_rgb["AUC"]), 4),
        },
        {
            "Experiment": "Exp3_RGB_ELA",
            "Threshold_Source": "Validation_Youden_J",
            "Optimal_Threshold": round(float(threshold_ela), 4),
            "Test_AUC": round(float(metrics_ela_raw["AUC"]), 4),
        },
    ]

    if has_hp:
        threshold_rows.append(
            {
                "Experiment": "Exp4_RGB_ELA_HP",
                "Threshold_Source": "Validation_Youden_J",
                "Optimal_Threshold": round(float(threshold_hp), 4),
                "Test_AUC": round(float(metrics_hp_raw["AUC"]), 4),
            }
        )

    df_thresholds = pd.DataFrame(threshold_rows)
    save_report(df_thresholds, "thresholds_report")

    # -----------------------------------------------------
    # METRICS COMPARISON
    # -----------------------------------------------------

    metric_keys = [
        "IoU",
        "F1",
        "Precision",
        "Recall",
        "AUC",
        "Pixel_Acc"
    ]

    data_dict = {

        "Metric": metric_keys,

        "Exp1_RGB_Baseline": [
            metrics_rgb[k] for k in metric_keys
        ],

        "Exp3_RGB_ELA_Raw": [
            metrics_ela_raw[k] for k in metric_keys
        ],

        "Exp3_RGB_ELA_Cleaned": [
            metrics_ela_clean[k] for k in metric_keys
        ]
    }

    if has_hp:

        data_dict["Exp4_RGB_ELA_HP_Raw"] = [
            metrics_hp_raw[k] for k in metric_keys
        ]

        data_dict["Exp4_RGB_ELA_HP_Cleaned"] = [
            metrics_hp_clean[k] for k in metric_keys
        ]

    df_results = pd.DataFrame(data_dict)

    print("\n" + "=" * 60)
    print("FINAL TEST RESULTS")
    print("=" * 60)

    print(
        df_results.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    save_report(
        df_results,
        "evaluation_report"
    )

    # -----------------------------------------------------
    # ROC CURVES
    # -----------------------------------------------------

    roc_entries = [

        {
            "label": "Exp 1: RGB Baseline",
            "y_true": true_rgb,
            "y_scores": scores_rgb,
            "color": "#1f77b4",
            "linestyle": "--"
        },

        {
            "label": "Exp 3: RGB + ELA",
            "y_true": true_ela,
            "y_scores": scores_ela,
            "color": "#2ca02c",
            "linestyle": "-"
        }
    ]

    if has_hp:

        roc_entries.append({

            "label": "Exp 4: RGB + ELA + High-Pass",
            "y_true": true_hp,
            "y_scores": scores_hp,
            "color": "#d62728",
            "linestyle": "-."

        })

    roc_path = RESULTS_DIR / "roc_curve.png"

    plot_roc_curves(
        roc_entries,
        roc_path
    )

    print(f"\nROC Curve saved: {roc_path}")

    # -----------------------------------------------------
    # VISUALIZATION MODEL
    # -----------------------------------------------------

    # RGB + ELA is the default visualization model.
    # Use High-Pass only when its checkpoint exists.

    if has_hp:

        vis_dataset = test_hp
        vis_model = model_hp
        vis_threshold = threshold_hp

    else:

        vis_dataset = test_ela
        vis_model = model_ela
        vis_threshold = threshold_ela

    # -----------------------------------------------------
    # SAVE SAMPLE VISUALIZATIONS
    # -----------------------------------------------------

    tampered_saved = 0
    authentic_saved = 0

    all_region_rows = []
    image_summary_rows = []

    print("\n" + "=" * 60)
    print("VISUALIZATION AND COPY-MOVE ANALYSIS")
    print("=" * 60)

    for idx in range(len(vis_dataset)):

        img_tensor, mask_tensor = vis_dataset[idx]

        is_tampered = mask_tensor.sum().item() > 0

        if is_tampered and tampered_saved < 4:

            tampered_saved += 1

            sample_name = f"tampered_sample_{tampered_saved}"

        elif (not is_tampered) and authentic_saved < 1:

            authentic_saved += 1

            sample_name = "authentic_sample_1"

        else:
            continue

        rows, summary, cm_res, img_summary = save_comparison_figure(

            img_tensor,
            mask_tensor,
            vis_model,
            DEVICE,
            RESULTS_DIR / f"{sample_name}.png",
            sample_name=sample_name,
            threshold=vis_threshold

        )

        all_region_rows.extend(rows)
        image_summary_rows.append(img_summary)

        print(
            f"{sample_name}: "
            f"Regions={summary['total_regions']} | "
            f"Tampered Area={summary['total_tampered_pct']}% | "
            f"Copy-Move Matches={cm_res['num_matches']}"
        )

        if tampered_saved >= 4 and authentic_saved >= 1:
            break

    # -----------------------------------------------------
    # IMAGE SUMMARY AND REGIONS REPORTS
    # -----------------------------------------------------

    if image_summary_rows:

        df_image_summary = pd.DataFrame(
            image_summary_rows
        )

        save_report(
            df_image_summary,
            "image_summary_report"
        )

    if all_region_rows:

        df_regions = pd.DataFrame(
            all_region_rows
        )

        save_report(
            df_regions,
            "regions_report"
        )

    # -----------------------------------------------------
    # FINISH
    # -----------------------------------------------------

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print(f"Results folder: {RESULTS_DIR}")

    print("\nGenerated files:")

    for file in RESULTS_DIR.iterdir():

        if file.is_file():
            print(f"- {file.name}")


# =========================================================
# RUN
# =========================================================

if __name__ == "__main__":

    try:
        evaluate_all()

    except Exception as e:

        print("\nERROR DURING EVALUATION:")
        print(str(e))

        raise