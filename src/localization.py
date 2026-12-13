import cv2
import numpy as np


def clean_mask_morphology(binary_mask, kernel_size=3):
    """تنظيف الماسك الثنائي باستخدام Morphological Opening ثم Closing."""
    mask_uint8 = (binary_mask > 0).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    opened = cv2.morphologyEx(mask_uint8, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    return (closed > 127).astype(np.uint8)


def analyze_tampered_regions(cleaned_mask, prob_map=None, min_area=12):
    """
    استخراج المناطق المتصلة وحساب تفاصيل كل منطقة مشبوهة:
    الإحداثيات، المساحة بالبكسل، نسبة المساحة، ومتوسط/أقصى ثقة.
    """
    mask_uint8 = (cleaned_mask > 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_uint8, connectivity=8)

    total_pixels = mask_uint8.shape[0] * mask_uint8.shape[1]
    regions = []

    for label_id in range(1, num_labels):  # 0 هي الخلفية
        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        w = int(stats[label_id, cv2.CC_STAT_WIDTH])
        h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        area = int(stats[label_id, cv2.CC_STAT_AREA])

        if area < min_area:
            continue

        area_pct = (area / total_pixels) * 100.0
        region_info = {
            "region_id": len(regions) + 1,
            "bbox": (x, y, w, h),
            "area_px": area,
            "area_pct": round(area_pct, 2),
        }

        if prob_map is not None:
            region_probs = prob_map[labels == label_id]
            if region_probs.size > 0:
                region_info["mean_conf"] = round(float(np.mean(region_probs)), 4)
                region_info["max_conf"] = round(float(np.max(region_probs)), 4)

        regions.append(region_info)

    total_tampered_px = int(sum(r["area_px"] for r in regions))
    total_tampered_pct = round(float(sum(r["area_pct"] for r in regions)), 2)

    summary = {
        "total_regions": len(regions),
        "total_tampered_px": total_tampered_px,
        "total_tampered_pct": total_tampered_pct,
        "is_tampered": len(regions) > 0 and total_tampered_pct >= 0.5,
    }

    return regions, summary


def draw_bounding_boxes(image_rgb, regions, box_color=(255, 255, 0), thickness=2):
    """
    رسم Bounding Boxes وترقيم كل منطقة مشبوهة على نسخة من الصورة.
    يتوقع صورة RGB قيمتها [0..255] uint8 أو [0..1] float.
    """
    if image_rgb.dtype != np.uint8:
        max_val = image_rgb.max()
        img_vis = (
            (image_rgb * 255.0).clip(0, 255).astype(np.uint8)
            if max_val <= 1.0
            else image_rgb.clip(0, 255).astype(np.uint8)
        )
    else:
        img_vis = image_rgb.copy()

    for reg in regions:
        x, y, w, h = reg["bbox"]
        rid = reg["region_id"]
        pct = reg["area_pct"]

        cv2.rectangle(img_vis, (x, y), (x + w, y + h), box_color, thickness)
        label_text = f"#{rid} ({pct:.1f}%)"
        text_y = y - 6 if y - 6 > 12 else min(y + h + 14, img_vis.shape[0] - 4)
        cv2.putText(
            img_vis,
            label_text,
            (x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            box_color,
            1,
            cv2.LINE_AA,
        )

    return img_vis