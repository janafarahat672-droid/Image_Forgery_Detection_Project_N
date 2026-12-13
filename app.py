"""
Image Forgery Detection & Forensic Localization — Forensic Studio (Streamlit)
Deep Learning (U-Net) + Classical Digital Image Processing
(ELA, High-Pass, Morphology, Region Analysis, Copy-Move Self-Similarity)
Theme: light-mode studio in soft pink & warm yellow.
"""

import sys
from pathlib import Path

# --------------------------------------------------------------------------
# Project paths (kept exactly as required) + make src/ importable
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

# Existing project modules (signatures untouched)
from dataset import compute_ela, compute_high_pass
from model import UNet
from localization import (
    clean_mask_morphology,
    analyze_tampered_regions,
    draw_bounding_boxes,
)
from copymove import detect_copymove_self_similarity

CKPT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"
IMG_SIZE = 128  # network / display resolution

# Model registry: label -> (file, in_channels, use_ela, use_highpass)
MODEL_REGISTRY = {
    "Exp 3: RGB + ELA (4-Ch)": ("best_unet_ela.pth", 4, True, False),
    "Exp 4: RGB + ELA + High-Pass (5-Ch)": ("best_unet_ela_hp.pth", 5, True, True),
    "Exp 1: RGB Baseline (3-Ch)": ("best_unet.pth", 3, False, False),
}

# --------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Forgery Forensic Studio",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# Custom CSS — light pink & yellow forensic studio
# Palette: pink #F8BBD0 / #FCE4EC / #EC407A | yellow #FFD54F / #FFF8E1 / #FBC02D
#          canvas #FFFDF9 / #FFF9FB | cards #FFFFFF | text #1F2937
# --------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* ---------- Canvas & typography ---------- */
    .stApp {
        background: radial-gradient(1200px 500px at 85% -10%, #FFF8E1 0%, rgba(255,248,225,0) 60%),
                    radial-gradient(900px 500px at -10% 0%, #FCE4EC 0%, rgba(252,228,236,0) 55%),
                    #FFFDF9;
        color: #1F2937;
    }
    h1, h2, h3, h4, h5, p, label, span, div { color: #1F2937; }
    .block-container { padding-top: 1.6rem; max-width: 1280px; }

    /* ---------- Hero banner ---------- */
    .hero {
        background: linear-gradient(120deg, #FCE4EC 0%, #FFF8E1 100%);
        border: 1px solid #F48FB1; border-radius: 18px;
        padding: 22px 28px; margin-bottom: 18px;
        box-shadow: 0 6px 22px rgba(236, 64, 122, 0.10);
        position: relative; overflow: hidden;
    }
    .hero::after {
        content: ""; position: absolute; right: -40px; top: -40px;
        width: 180px; height: 180px; border-radius: 50%;
        background: radial-gradient(circle, rgba(251,192,45,0.35), rgba(251,192,45,0) 70%);
    }
    .hero-title { font-size: 1.85rem; font-weight: 800; margin: 0; letter-spacing: .2px; }
    .hero-sub { color: #4B5563; font-size: 0.95rem; margin-top: 6px; max-width: 760px; }
    .chip-row { margin-top: 12px; }
    .chip {
        display: inline-block; margin: 0 6px 4px 0; padding: 3px 12px;
        border-radius: 999px; font-size: .74rem; font-weight: 700; letter-spacing: .4px;
        background: #FFFFFF; border: 1px solid #FFE082; color: #8D6E00;
    }
    .chip.pink { border-color: #F48FB1; color: #C2185B; }

    /* ---------- KPI cards ---------- */
    .kpi-card {
        background: #FFFFFF; border: 1px solid #FFE082; border-radius: 16px;
        padding: 14px 18px; height: 100%;
        box-shadow: 0 4px 16px rgba(31,41,55,0.06);
        border-top: 4px solid #F48FB1;
    }
    .kpi-card.yellow { border-top-color: #FBC02D; }
    .kpi-label { color: #6B7280; font-size: .7rem; font-weight: 700;
                 text-transform: uppercase; letter-spacing: 1.1px; }
    .kpi-value { color: #1F2937; font-size: 1.65rem; font-weight: 800; margin-top: 4px; }

    /* ---------- Badges / pills ---------- */
    .badge { display: inline-block; padding: 4px 14px; border-radius: 999px;
             font-weight: 800; font-size: .95rem; }
    .badge-bad  { background: #FCE4EC; color: #C2185B; border: 1.5px solid #EC407A; }
    .badge-good { background: #FFF8E1; color: #8D6E00; border: 1.5px solid #FBC02D; }
    .pill { display: inline-block; padding: 2px 10px; margin: 2px 4px 2px 0;
            border-radius: 999px; font-size: .72rem; font-weight: 700;
            background: #FFF8E1; border: 1px solid #FFD54F; color: #8D6E00; }
    .pill.pink { background: #FCE4EC; border-color: #F8BBD0; color: #C2185B; }
    .pill.off  { background: #F3F4F6; border-color: #E5E7EB; color: #6B7280; }

    /* ---------- Image cards ---------- */
    [data-testid="stImage"] img {
        border-radius: 12px; border: 1px solid #F8BBD0;
        box-shadow: 0 3px 12px rgba(236,64,122,0.10);
    }
    .img-caption { color: #6B7280; font-size: .8rem; font-weight: 600;
                   text-align: center; margin: 2px 0 12px 0; }

    /* ---------- Section headings ---------- */
    .section-title { font-size: 1.05rem; font-weight: 800; margin: 18px 0 8px 0;
                     padding-left: 10px; border-left: 5px solid #FBC02D; }

    /* ---------- Tabs ---------- */
    .stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid #F8BBD0; }
    .stTabs [data-baseweb="tab"] {
        background: #FFFFFF; border: 1px solid #F8BBD0; border-bottom: none;
        border-radius: 10px 10px 0 0; padding: 8px 18px; color: #4B5563; font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background: #FFF8E1 !important; color: #C2185B !important;
        border-color: #EC407A !important; border-top: 3px solid #FBC02D !important;
    }
    .stTabs [data-baseweb="tab-highlight"] { background: #EC407A !important; }

    /* ---------- Sidebar: Control Panel ---------- */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #FFF9FB 0%, #FFF8E1 100%);
        border-right: 1px solid #F8BBD0;
    }
    .cp-header {
        background: linear-gradient(120deg, #F8BBD0, #FFE082);
        border-radius: 14px; padding: 12px 16px; margin-bottom: 10px;
        border: 1px solid #F48FB1;
    }
    .cp-header .t { font-weight: 800; font-size: 1.05rem; }
    .cp-header .s { font-size: .75rem; color: #4B5563; }
    .cp-section {
        font-size: .72rem; font-weight: 800; letter-spacing: 1.2px; text-transform: uppercase;
        color: #C2185B; margin: 14px 0 4px 2px;
    }
    /* soft card behind grouped widgets */
    section[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] {
        background: #FFFFFF; border: 1px solid #F8BBD0 !important;
        border-radius: 14px; box-shadow: 0 3px 10px rgba(236,64,122,0.07);
    }

    /* ---------- Widget accents (native widgets stay functional) ---------- */
    div[data-baseweb="slider"] div[role="slider"] { background-color: #FBC02D !important;
                                                   box-shadow: 0 0 0 3px #FFF8E1; }
    div[data-testid="stSlider"] [data-testid="stTickBarMin"],
    div[data-testid="stSlider"] [data-testid="stTickBarMax"] { color: #6B7280; }
    div[data-baseweb="select"] > div { border-color: #F8BBD0 !important; background: #FFFFFF; }
    .stToggle label span { color: #1F2937; }
    [data-testid="stFileUploader"] section {
        background: #FFFDF9; border: 2px dashed #F48FB1; border-radius: 12px;
    }
    [data-testid="stFileUploader"] button {
        background: #FFD54F; color: #1F2937; border: 1px solid #FBC02D; font-weight: 700;
    }
    [data-testid="stDataFrame"] { border: 1px solid #FFE082; border-radius: 12px; overflow: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def kpi(label: str, value_html: str, accent: str = "pink") -> str:
    """Return HTML for one KPI card (accent: 'pink' or 'yellow')."""
    cls = "kpi-card yellow" if accent == "yellow" else "kpi-card"
    return (
        f'<div class="{cls}"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value_html}</div></div>'
    )


def section(title: str):
    """Render a styled section heading."""
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)


def caption(text: str):
    st.markdown(f'<div class="img-caption">{text}</div>', unsafe_allow_html=True)


def to_uint8(arr) -> np.ndarray:
    """Convert any array to a safe uint8 [0..255] image (RGB or grayscale)."""
    if arr is None:
        return np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    a = np.asarray(arr)
    if a.size == 0:
        return np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    if a.dtype == np.uint8:
        return a
    if a.dtype == bool:
        return a.astype(np.uint8) * 255
    a = np.nan_to_num(a.astype(np.float32))
    lo, hi = float(a.min()), float(a.max())
    if lo >= 0.0 and hi <= 1.0:          # already normalised [0, 1]
        return (a * 255.0).clip(0, 255).astype(np.uint8)
    if hi - lo < 1e-8:                   # flat image
        return np.zeros_like(a, dtype=np.uint8)
    return ((a - lo) / (hi - lo) * 255.0).clip(0, 255).astype(np.uint8)


def mask_to_display(mask) -> np.ndarray:
    """Binary mask (0/1 or bool) -> uint8 0/255 image."""
    return (np.asarray(mask) > 0).astype(np.uint8) * 255


def to_gray_2d(arr) -> np.ndarray:
    """Collapse an (H,W), (H,W,1) or (H,W,3) map to a 2-D float32 array."""
    a = np.asarray(arr).astype(np.float32)
    if a.ndim == 3:
        a = a.mean(axis=2)
    return a


def to_model_channel(arr) -> np.ndarray:
    """Single-channel float32 model input in [0,1] (uint8 -> /255)."""
    raw = np.asarray(arr)
    g = to_gray_2d(raw)
    if raw.dtype == np.uint8 or g.max() > 1.5:
        g = g / 255.0
    return g.astype(np.float32)


def get_field(obj, names, default=None):
    """Read the first available key/attribute from a dict or object."""
    for n in names:
        if isinstance(obj, dict) and n in obj and obj[n] is not None:
            return obj[n]
        if hasattr(obj, n) and getattr(obj, n) is not None:
            return getattr(obj, n)
    return default


def extract_regions_list(raw_regions) -> list:
    """
    Normalize output of analyze_tampered_regions into a clean list of dicts
    containing 'bbox' (x, y, w, h) so draw_bounding_boxes never fails.
    """
    if raw_regions is None:
        return []

    # Handle (regions, summary) tuple if returned
    if isinstance(raw_regions, tuple) and len(raw_regions) >= 1 and isinstance(raw_regions[0], list):
        raw_regions = raw_regions[0]

    if not isinstance(raw_regions, (list, tuple)):
        return []

    cleaned_list = []
    for idx, r in enumerate(raw_regions, start=1):
        if isinstance(r, dict) and "bbox" in r:
            bbox = tuple(int(v) for v in list(r["bbox"])[:4])
            item = dict(r)
            item["bbox"] = bbox
            item.setdefault("region_id", idx)
            cleaned_list.append(item)
        elif isinstance(r, (list, tuple)):
            # Case A: [x, y, w, h]
            if len(r) == 4 and all(isinstance(v, (int, float, np.integer, np.floating)) for v in r):
                cleaned_list.append({
                    "region_id": idx,
                    "bbox": tuple(int(v) for v in r),
                })
            # Case B: ((x, y, w, h), ...)
            elif len(r) > 0 and isinstance(r[0], (list, tuple)) and len(r[0]) == 4:
                cleaned_list.append({
                    "region_id": idx,
                    "bbox": tuple(int(v) for v in r[0]),
                })

    return cleaned_list


# --------------------------------------------------------------------------
# Model loading (cached)
# --------------------------------------------------------------------------
def available_models() -> dict:
    """Filter registry down to checkpoints that actually exist."""
    return {k: v for k, v in MODEL_REGISTRY.items() if (CKPT_DIR / v[0]).is_file()}


@st.cache_resource(show_spinner="Loading U-Net checkpoint…")
def load_model(ckpt_name: str, in_channels: int):
    """Build the UNet and load weights (handles raw or wrapped state_dicts)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = UNet(in_channels=in_channels, out_channels=1)
    state = torch.load(CKPT_DIR / ckpt_name, map_location=device)
    if isinstance(state, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    net.load_state_dict(state)
    net.to(device).eval()
    return net, device


# --------------------------------------------------------------------------
# Pipeline pieces
# --------------------------------------------------------------------------
def load_uploaded_image(file) -> np.ndarray:
    """Read upload -> RGB uint8 resized to 128x128."""
    img = Image.open(file).convert("RGB")
    arr = np.array(img, dtype=np.uint8)
    return cv2.resize(arr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


def build_input(img_rgb, ela, hp, use_ela, use_hp) -> torch.Tensor:
    """Stack RGB (+ELA) (+High-Pass) channels into a (1,C,H,W) tensor."""
    rgb = img_rgb.astype(np.float32) / 255.0
    chans = [rgb[..., i] for i in range(3)]
    if use_ela:
        chans.append(to_model_channel(ela))
    if use_hp:
        chans.append(to_model_channel(hp))
    x = np.stack(chans, axis=0)[None]                       # (1,C,H,W)
    return torch.from_numpy(np.ascontiguousarray(x)).float()


@torch.no_grad()
def predict_prob_map(net, device, x: torch.Tensor) -> np.ndarray:
    """Run the network and return a (H,W) probability map in [0,1]."""
    out = net(x.to(device)).detach().cpu().numpy().squeeze().astype(np.float32)
    out = np.nan_to_num(out)
    # If the net outputs logits, squash with a sigmoid; otherwise keep as is.
    if out.min() < 0.0 or out.max() > 1.0:
        out = 1.0 / (1.0 + np.exp(-out))
    return np.clip(out, 0.0, 1.0)


def regions_to_rows(regions, cleaned_mask, prob_map) -> list:
    """
    Normalise whatever analyze_tampered_regions returns into table rows.
    Missing fields (area / confidences) are recomputed from the mask & prob map.
    """
    rows = []
    total_px = float(cleaned_mask.size) if cleaned_mask is not None else 1.0
    for i, r in enumerate(regions or [], start=1):
        bbox = get_field(r, ["bbox", "box", "bounding_box"])
        if bbox is None:
            x, y = get_field(r, ["x"], 0), get_field(r, ["y"], 0)
            w, h = get_field(r, ["w", "width"], 0), get_field(r, ["h", "height"], 0)
            bbox = (x, y, w, h)
        x, y, w, h = [int(v) for v in list(bbox)[:4]]

        # Pixels of the cleaned mask inside this bbox (safe slicing)
        sub_mask = cleaned_mask[max(y, 0): y + max(h, 0), max(x, 0): x + max(w, 0)] > 0
        sub_prob = prob_map[max(y, 0): y + max(h, 0), max(x, 0): x + max(w, 0)]

        area = get_field(r, ["area", "area_px"])
        if area is None:
            area = int(sub_mask.sum()) if sub_mask.size else 0
        area = float(area)

        mean_c = get_field(r, ["mean_conf", "mean_confidence", "mean_prob"])
        max_c = get_field(r, ["max_conf", "max_confidence", "max_prob"])
        if (mean_c is None or max_c is None) and sub_mask.any():
            vals = sub_prob[sub_mask]
            mean_c = float(vals.mean()) if mean_c is None else mean_c
            max_c = float(vals.max()) if max_c is None else max_c

        rows.append({
            "Region ID": i,
            "BBox (x, y, w, h)": f"({x}, {y}, {w}, {h})",
            "Area (px)": int(round(area)),
            "Area (%)": round(100.0 * area / total_px, 2) if total_px > 0 else 0.0,
            "Mean Conf": round(float(mean_c), 3) if mean_c is not None else 0.0,
            "Max Conf": round(float(max_c), 3) if max_c is not None else 0.0,
        })
    return rows


def make_heatmap_overlay(img_rgb, prob_map, alpha=0.5) -> np.ndarray:
    """JET heatmap of the probability map blended with the original."""
    heat = cv2.applyColorMap((prob_map * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(img_rgb, 1 - alpha, heat, alpha, 0)


def parse_copymove(result):
    """
    Flexibly interpret detect_copymove_self_similarity's return value.
    Returns (vis_image, n_pairs, score_pct).
    """
    vis, pairs, score = None, [], None
    if isinstance(result, dict):
        vis = get_field(result, ["vis_image", "vis", "visualization"])
        pairs = get_field(result, ["pairs", "matches", "matched_pairs"], [])
        score = get_field(result, ["score", "similarity_score", "self_similarity"])
    elif isinstance(result, (tuple, list)):
        for item in result:
            if isinstance(item, np.ndarray) and item.ndim >= 2 and item.size > 64 and vis is None:
                vis = item
            elif isinstance(item, (list, tuple)) and len(item) and not np.isscalar(item[0]):
                pairs = item
            elif isinstance(item, (int, float, np.floating)) and score is None:
                score = float(item)
    n_pairs = len(pairs) if pairs is not None else 0
    if score is None:
        score = min(1.0, n_pairs / 40.0)   # fallback: fraction of max_pairs
    score = float(score)
    score_pct = score * 100.0 if score <= 1.0 else score
    return vis, n_pairs, max(0.0, min(100.0, score_pct))


# --------------------------------------------------------------------------
# Sidebar — structured Control Panel
# --------------------------------------------------------------------------
models = available_models()

with st.sidebar:
    st.markdown(
        '<div class="cp-header"><div class="t">🎛️ Control Panel</div>'
        '<div class="s">Tune the model, post-processing and detectors</div></div>',
        unsafe_allow_html=True,
    )

    # --- Group 1: Model ---
    st.markdown('<div class="cp-section">① Model</div>', unsafe_allow_html=True)
    with st.container(border=True):
        if models:
            labels = list(models.keys())
            default_idx = labels.index("Exp 3: RGB + ELA (4-Ch)") if "Exp 3: RGB + ELA (4-Ch)" in labels else 0
            model_label = st.selectbox("Checkpoint", labels, index=default_idx)
            _, sel_ch, sel_ela, sel_hp = models[model_label]
            st.markdown(
                f'<span class="pill pink">{sel_ch} channels</span>'
                f'<span class="pill {"" if sel_ela else "off"}">ELA {"on" if sel_ela else "off"}</span>'
                f'<span class="pill {"" if sel_hp else "off"}">High-Pass {"on" if sel_hp else "off"}</span>',
                unsafe_allow_html=True,
            )
        else:
            model_label = None
            st.error("No checkpoints found in `checkpoints/`. Expected: "
                     "`best_unet_ela.pth`, `best_unet_ela_hp.pth` or `best_unet.pth`.")
        threshold = st.slider("Prediction threshold", 0.10, 0.90, 0.60, 0.05)

    # --- Group 2: Post-processing ---
    st.markdown('<div class="cp-section">② Post-processing</div>', unsafe_allow_html=True)
    with st.container(border=True):
        use_morph = st.toggle("Morphological cleaning (Opening + Closing)", value=True)
        kernel_size = st.selectbox("Kernel size", [3, 5], index=0, disabled=not use_morph)
        min_area = st.slider("Minimum region area (px)", 5, 100, 12, 1)

    # --- Group 3: Copy-Move ---
    st.markdown('<div class="cp-section">③ Copy-Move Detector</div>', unsafe_allow_html=True)
    with st.container(border=True):
        cm_thresh = st.slider("Similarity threshold", 0.80, 0.99, 0.90, 0.01)

    # --- Group 4: Input ---
    st.markdown('<div class="cp-section">④ Input Image</div>', unsafe_allow_html=True)
    with st.container(border=True):
        uploaded = st.file_uploader(
            "Upload image", type=["jpg", "jpeg", "png", "tif", "tiff"],
            label_visibility="collapsed",
        )
        if uploaded is not None:
            st.markdown(f'<span class="pill">✓ {uploaded.name}</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="pill off">Awaiting image</span>', unsafe_allow_html=True)

# --------------------------------------------------------------------------
# Run the pipeline (only when an image + model are available)
# --------------------------------------------------------------------------
pipeline_ready = uploaded is not None and model_label is not None
if pipeline_ready:
    ckpt_name, in_ch, use_ela, use_hp = models[model_label]
    img_rgb = load_uploaded_image(uploaded)

    # Classical forensic maps (always computed for display)
    ela = compute_ela(img_rgb, quality=90)
    hp = compute_high_pass(img_rgb)

    # Deep-learning prediction
    net, device = load_model(ckpt_name, in_ch)
    x = build_input(img_rgb, ela, hp, use_ela, use_hp)
    prob_map = predict_prob_map(net, device, x)

    # Binarise -> optional morphology -> region analysis
    binary = (prob_map >= threshold).astype(np.uint8)
    cleaned = clean_mask_morphology(binary, kernel_size=kernel_size) if use_morph else binary
    cleaned = (np.asarray(cleaned) > 0).astype(np.uint8)

    raw_regions = analyze_tampered_regions(cleaned, prob_map=prob_map, min_area=min_area)
    regions = extract_regions_list(raw_regions)
    rows = regions_to_rows(regions, cleaned, prob_map)

    # KPIs (all guarded against empty masks / zero division)
    mask_px = int(cleaned.sum())
    area_pct = 100.0 * mask_px / cleaned.size if cleaned.size > 0 else 0.0
    peak_conf = float(prob_map[cleaned > 0].max()) if mask_px > 0 else float(prob_map.max())
    n_regions = len(rows)
    is_tampered = n_regions > 0

    # Visual layers
    boxes_img = (draw_bounding_boxes(img_rgb.copy(), regions, box_color=(255, 255, 0), thickness=2)
                 if len(regions) > 0 else img_rgb.copy())
    heat_img = make_heatmap_overlay(img_rgb, prob_map)

# --------------------------------------------------------------------------
# Header banner
# --------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="hero-title">🔍 Image Forgery Detection &amp; Forensic Localization</div>
      <div class="hero-sub">
        A hybrid forensic workbench: a U-Net segments suspicious pixels while classical
        digital image processing (ELA, high-pass filtering, morphology, region analysis and
        copy-move self-similarity) explains and verifies the result.
      </div>
      <div class="chip-row">
        <span class="chip pink">DEEP LEARNING · U-NET</span>
        <span class="chip">ELA</span>
        <span class="chip">HIGH-PASS</span>
        <span class="chip pink">MORPHOLOGY</span>
        <span class="chip">COPY-MOVE</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# KPI strip (always visible above the tabs)
# --------------------------------------------------------------------------
k1, k2, k3, k4 = st.columns(4)
if pipeline_ready:
    badge = ('<span class="badge badge-bad">Tampered</span>' if is_tampered
             else '<span class="badge badge-good">Authentic / Low Risk</span>')
    k1.markdown(kpi("Verdict", badge), unsafe_allow_html=True)
    k2.markdown(kpi("Total Tampered Area", f"{area_pct:.2f}%", "yellow"), unsafe_allow_html=True)
    k3.markdown(kpi("Detected Regions", str(n_regions)), unsafe_allow_html=True)
    k4.markdown(kpi("Peak Confidence", f"{peak_conf:.2f}", "yellow"), unsafe_allow_html=True)
else:
    k1.markdown(kpi("Verdict", '<span class="badge badge-good">—</span>'), unsafe_allow_html=True)
    k2.markdown(kpi("Total Tampered Area", "—", "yellow"), unsafe_allow_html=True)
    k3.markdown(kpi("Detected Regions", "—"), unsafe_allow_html=True)
    k4.markdown(kpi("Peak Confidence", "—", "yellow"), unsafe_allow_html=True)

if model_label is None:
    st.error("⚠️ No model checkpoints available — add a `.pth` file to `checkpoints/` to enable analysis.")
elif uploaded is None:
    st.info("⬅️ Upload an image in the Control Panel to start the forensic analysis.")

st.write("")
tab_loc, tab_cm, tab_abl = st.tabs(
    ["🧭 Forensic Localization", "🧬 Copy-Move Self-Similarity", "📊 Ablation Study & ROC"]
)

# --------------------------------------------------------------------------
# Tab 1: Forensic Localization
# --------------------------------------------------------------------------
with tab_loc:
    if not pipeline_ready:
        st.info("The 6-panel inspection grid will appear here once an image is analysed.")
    else:
        section("Visual Inspection Grid")
        panels = [
            ("Original (128×128)", to_uint8(img_rgb)),
            ("ELA Map", to_uint8(ela)),
            ("High-Pass / Edge Map", to_uint8(hp)),
            ("Cleaned Binary Mask", mask_to_display(cleaned)),
            ("Bounding Boxes Overlay", to_uint8(boxes_img)),
            ("Probability Heatmap Overlay (JET)", to_uint8(heat_img)),
        ]
        for row_start in (0, 3):
            cols = st.columns(3)
            for col, (title, im) in zip(cols, panels[row_start:row_start + 3]):
                with col:
                    st.image(im, width="stretch")
                    caption(title)

        section("Detected Regions")
        if rows:
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        else:
            st.success(f"No regions exceed the minimum area of {min_area} px — "
                       "the image appears authentic at the current settings.")

# --------------------------------------------------------------------------
# Tab 2: Copy-Move Self-Similarity
# --------------------------------------------------------------------------
with tab_cm:
    if not pipeline_ready:
        st.info("Upload an image to run copy-move self-similarity analysis.")
    else:
        try:
            cm_result = detect_copymove_self_similarity(
                img_rgb,
                block_size=12, stride=6, min_distance=16, min_std=6.0,
                similarity_threshold=cm_thresh, max_pairs=40,
            )
            cm_vis, cm_pairs, cm_score = parse_copymove(cm_result)
        except Exception as exc:  # keep the UI alive on unexpected failures
            st.error(f"Copy-move analysis failed: {exc}")
            cm_vis, cm_pairs, cm_score = None, 0, 0.0

        detected = cm_pairs > 0
        m1, m2, m3 = st.columns(3)
        cm_badge = ('<span class="badge badge-bad">Detected</span>' if detected
                    else '<span class="badge badge-good">Not Prominent</span>')
        m1.markdown(kpi("Copy-Move Indicator", cm_badge), unsafe_allow_html=True)
        m2.markdown(kpi("Matched Block Pairs", str(cm_pairs), "yellow"), unsafe_allow_html=True)
        m3.markdown(kpi("Self-Similarity Score", f"{cm_score:.1f}%"), unsafe_allow_html=True)

        section("Original vs. Copy-Move Matches")
        left, right = st.columns(2)
        with left:
            st.image(to_uint8(img_rgb), width="stretch")
            caption("Original")
        with right:
            if cm_vis is not None and np.asarray(cm_vis).size > 0:
                st.image(to_uint8(cm_vis), width="stretch")
            else:
                st.image(to_uint8(img_rgb), width="stretch")
            caption("Matched blocks &amp; connecting lines")

# --------------------------------------------------------------------------
# Tab 3: Ablation Study & ROC (independent of the uploaded image)
# --------------------------------------------------------------------------
with tab_abl:
    section("Ablation Study")
    csv_path = RESULTS_DIR / "evaluation_report.csv"
    if csv_path.is_file():
        try:
            df = pd.read_csv(csv_path)
            num_cols = df.select_dtypes(include="number").columns
            st.dataframe(
                df.style.format({c: "{:.4f}" for c in num_cols}),
                width="stretch", hide_index=True,
            )
        except Exception as exc:
            st.warning(f"Could not read `evaluation_report.csv`: {exc}")
    else:
        st.warning("`results/evaluation_report.csv` not found yet — run the evaluation script to generate it.")

    section("ROC Curve")
    roc_path = RESULTS_DIR / "roc_curve.png"
    if roc_path.is_file():
        st.image(str(roc_path), width="stretch")
    else:
        st.warning("`results/roc_curve.png` not found yet — run the evaluation script to generate it.")

    section("Saved Comparison Figures")
    samples = (sorted(RESULTS_DIR.glob("tampered_sample_*.png"))
               + sorted(RESULTS_DIR.glob("authentic_sample_*.png")))
    if samples:
        choice = st.selectbox("Select a sample", [p.name for p in samples])
        st.image(str(RESULTS_DIR / choice), width="stretch")
    else:
        st.info("No `tampered_sample_*.png` / `authentic_sample_*.png` figures found in `results/`.")