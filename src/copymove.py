import cv2
import numpy as np


def detect_copymove_self_similarity(
    image_rgb,
    block_size=12,
    stride=6,
    min_distance=16,
    min_std=6.0,
    similarity_threshold=0.90,
    max_pairs=40,
):
    """
    كشف التطابق الذاتي داخل نفس الصورة (Copy-Move Detection) عبر Block Matching
    مع تصفية المسافة المكانية والتباين لتقليل التطابقات الكاذبة في المناطق الملساء.
    """
    if image_rgb.dtype != np.uint8:
        img_u8 = (
            (np.clip(image_rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
            if image_rgb.max() <= 1.0
            else np.clip(image_rgb, 0.0, 255.0).astype(np.uint8)
        )
    else:
        img_u8 = image_rgb

    gray = cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape

    if h < block_size or w < block_size:
        return {
            "has_copymove": False,
            "num_matches": 0,
            "similarity_score": 0.0,
            "matched_pairs": [],
            "vis_image": img_u8.copy(),
        }

    patches = []
    coords = []  # (x, y) أعلى يسار البلوك

    for y in range(0, h - block_size + 1, stride):
        for x in range(0, w - block_size + 1, stride):
            patch = gray[y : y + block_size, x : x + block_size]
            std_val = float(np.std(patch))
            if std_val < min_std:
                continue

            vec = patch.flatten()
            vec = vec - np.mean(vec)
            norm = float(np.linalg.norm(vec))
            if norm < 1e-6:
                continue

            patches.append(vec / norm)
            coords.append((x, y))

    if len(patches) < 2:
        return {
            "has_copymove": False,
            "num_matches": 0,
            "similarity_score": 0.0,
            "matched_pairs": [],
            "vis_image": img_u8.copy(),
        }

    feat_matrix = np.array(patches, dtype=np.float32)
    coords_arr = np.array(coords, dtype=np.float32)

    sim_matrix = feat_matrix @ feat_matrix.T

    centers = coords_arr + (block_size / 2.0)
    dx = centers[:, 0:1] - centers[:, 0:1].T
    dy = centers[:, 1:2] - centers[:, 1:2].T
    dist_matrix = np.sqrt(dx ** 2 + dy ** 2)

    upper_mask = np.triu(np.ones_like(sim_matrix, dtype=bool), k=1)
    valid_mask = upper_mask & (dist_matrix >= min_distance) & (sim_matrix >= similarity_threshold)

    row_idx, col_idx = np.where(valid_mask)
    if len(row_idx) == 0:
        return {
            "has_copymove": False,
            "num_matches": 0,
            "similarity_score": 0.0,
            "matched_pairs": [],
            "vis_image": img_u8.copy(),
        }

    scores = sim_matrix[row_idx, col_idx]
    sorted_order = np.argsort(-scores)
    row_idx = row_idx[sorted_order][:max_pairs]
    col_idx = col_idx[sorted_order][:max_pairs]
    scores = scores[sorted_order][:max_pairs]

    matched_pairs = []
    vis_img = img_u8.copy()

    for i, j, sc in zip(row_idx, col_idx, scores):
        x1, y1 = coords[int(i)]
        x2, y2 = coords[int(j)]
        c1 = (int(x1 + block_size / 2), int(y1 + block_size / 2))
        c2 = (int(x2 + block_size / 2), int(y2 + block_size / 2))

        matched_pairs.append(
            {
                "box1": (int(x1), int(y1), int(block_size), int(block_size)),
                "box2": (int(x2), int(y2), int(block_size), int(block_size)),
                "similarity": round(float(sc), 4),
            }
        )

        cv2.rectangle(vis_img, (x1, y1), (x1 + block_size, y1 + block_size), (0, 255, 255), 1)
        cv2.rectangle(vis_img, (x2, y2), (x2 + block_size, y2 + block_size), (255, 0, 255), 1)
        cv2.line(vis_img, c1, c2, (0, 255, 0), 1)

    total_blocks = max(1, ((h - block_size) // stride + 1) * ((w - block_size) // stride + 1))
    similarity_score = round(min(100.0, (len(matched_pairs) / total_blocks) * 100.0 * 5.0), 2)

    return {
        "has_copymove": len(matched_pairs) >= 2,
        "num_matches": int(len(matched_pairs)),
        "similarity_score": similarity_score,
        "matched_pairs": matched_pairs,
        "vis_image": vis_img,
    }