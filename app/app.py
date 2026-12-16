"""Streamlit demo: upload an image, see the CIFAR-10 prediction and its Grad-CAM heatmap.

    streamlit run app/app.py
"""

from __future__ import annotations

import io
import sys
import tempfile
from html import escape
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # lets the app run without `pip install -e .`

from cifar10cls.constants import CIFAR10_CLASSES  # noqa: E402
from cifar10cls.gradcam import explain_image  # noqa: E402
from cifar10cls.train import load_checkpoint  # noqa: E402

st.set_page_config(page_title="CIFAR-10 Classifier · Grad-CAM", page_icon="🔎", layout="wide")

CSS = """
<style>
:root { --ink:#1f2933; --muted:#616e7c; --line:#e4e7eb; --soft:#f5f7fa; --accent:#2f6fde; }
.block-container { padding-top: 2.2rem; max-width: 1180px; }
h1, h2, h3 { letter-spacing: -0.01em; }
.hero h1 { font-size: 2rem; margin: 0 0 .25rem 0; }
.hero p { color: var(--muted); font-size: 1.02rem; margin: 0; max-width: 46rem; }
.chips { display:flex; flex-wrap:wrap; gap:.5rem; margin: .9rem 0 .2rem 0; }
.chip { border:1px solid var(--line); background:var(--soft); border-radius:999px;
        padding:.2rem .7rem; font-size:.82rem; color:var(--ink); }
.chip b { font-weight:600; }
.card-label { font-size:.78rem; text-transform:uppercase; letter-spacing:.06em; color:var(--muted);
              margin: 0 0 .4rem 0; font-weight:600; }
.verdict { border:1px solid var(--line); border-radius:14px; padding:1rem 1.1rem; margin-bottom:.9rem; }
.verdict .cls { font-size:1.7rem; font-weight:700; color:var(--ink); line-height:1.1; text-transform:capitalize; }
.verdict .conf { color:var(--muted); font-size:.92rem; margin-top:.25rem; }
.bar-row { display:grid; grid-template-columns: 6.2rem 1fr 3.2rem; align-items:center; gap:.6rem;
           margin:.28rem 0; font-size:.88rem; }
.bar-row .name { color:var(--ink); text-transform:capitalize; }
.bar-track { background:var(--soft); border-radius:6px; height:.62rem; overflow:hidden; }
.bar-fill { background:#9aa5b1; height:100%; border-radius:6px; }
.bar-row.top .bar-fill { background:var(--accent); }
.bar-row.top .name { font-weight:600; }
.bar-row .pct { text-align:right; font-variant-numeric: tabular-nums; color:var(--muted); }
.note { color:var(--muted); font-size:.85rem; }
.note.warn { color:#8a5a00; background:#fff8e6; border:1px solid #f5d98b; border-radius:10px;
             padding:.55rem .75rem; margin-top:.6rem; }
.empty { border:1px dashed #cbd2d9; border-radius:14px; padding:1.4rem 1.5rem; background:var(--soft); }
.empty h3 { margin-top:0; font-size:1.2rem; }
.steps { display:grid; grid-template-columns:repeat(auto-fit, minmax(14rem, 1fr)); gap:.8rem; margin:1.2rem 0 1rem 0; }
.step { border:1px solid var(--line); border-radius:14px; padding:.9rem 1rem; }
.step b { display:block; color:var(--ink); margin:.35rem 0 .2rem 0; }
.step p { color:var(--muted); font-size:.88rem; margin:0; }
.step .num { display:inline-grid; place-items:center; width:1.6rem; height:1.6rem; border-radius:50%;
             background:var(--accent); color:#fff; font-size:.8rem; font-weight:700; }
.chip { text-transform:capitalize; }
[data-testid="stImage"] img { border-radius:10px; }
[data-testid="stImageCaption"], .stImage figcaption { color:var(--muted); }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------------------------
def find_checkpoints() -> dict[str, Path]:
    found: dict[str, Path] = {}
    for path in sorted((ROOT / "weights").glob("*.pt")):
        found[f"weights/{path.name}"] = path
    for path in sorted((ROOT / "runs").glob("*/best.pt")):
        found[f"runs/{path.parent.name}/best.pt"] = path
    return found


@st.cache_resource(show_spinner="Loading model…")
def get_model(path: str, mtime: float):
    del mtime  # part of the cache key, so a retrained checkpoint is picked up
    model, ckpt = load_checkpoint(path, "cpu")
    return model, ckpt


@st.cache_resource(show_spinner="Loading uploaded checkpoint…")
def get_uploaded_model(data: bytes):
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as fh:
        fh.write(data)
    return load_checkpoint(fh.name, "cpu")


def model_chips(ckpt: dict) -> str:
    metrics = ckpt.get("metrics", {}) or {}
    chips = [f"<span class='chip'>Model <b>{escape(str(ckpt.get('model')))}</b></span>"]
    acc = metrics.get("test_accuracy") or metrics.get("best_acc")
    if acc is not None:
        chips.append(f"<span class='chip'>Test accuracy <b>{100 * acc:.2f}%</b></span>")
    if metrics.get("params"):
        chips.append(f"<span class='chip'>Parameters <b>{metrics['params'] / 1e6:.1f}M</b></span>")
    if ckpt.get("epoch"):
        chips.append(f"<span class='chip'>Epochs <b>{ckpt['epoch']}</b></span>")
    if ckpt.get("temperature"):
        chips.append(f"<span class='chip'>Calibrated <b>T = {ckpt['temperature']:.2f}</b></span>")
    return "<div class='chips'>" + "".join(chips) + "</div>"


def normalised_entropy(probs: np.ndarray) -> float:
    """0 when all probability is on one class, 1 when it is spread evenly over all ten."""
    p = np.clip(probs, 1e-12, 1.0)
    return float(-(p * np.log(p)).sum() / np.log(len(p)))


def to_image(arr: np.ndarray) -> Image.Image:
    return Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))


def prob_bars(probs: np.ndarray, k: int) -> str:
    order = np.argsort(-probs)[:k]
    rows = []
    for rank, i in enumerate(order):
        p = float(probs[i])
        rows.append(
            f"<div class='bar-row{' top' if rank == 0 else ''}'>"
            f"<span class='name'>{CIFAR10_CLASSES[i]}</span>"
            f"<div class='bar-track'><div class='bar-fill' style='width:{max(p * 100, 0.6):.1f}%'></div></div>"
            f"<span class='pct'>{p * 100:.1f}%</span></div>"
        )
    return "".join(rows)


def blend(image: np.ndarray, heat: np.ndarray, alpha: float, cmap: str) -> np.ndarray:
    import matplotlib

    colours = matplotlib.colormaps[cmap](heat)[..., :3]
    return np.clip((1 - alpha) * image + alpha * colours, 0, 1)


# ---------------------------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Model")
    checkpoints = find_checkpoints()
    choice = None
    if checkpoints:
        choice = st.selectbox("Checkpoint", list(checkpoints), help="Files in weights/ and runs/*/best.pt")
    uploaded_ckpt = st.file_uploader(
        "…or upload a checkpoint (.pt)" if checkpoints else "Upload a checkpoint (.pt)",
        type=["pt"],
        help="A best.pt or exported file from this project.",
    )

model = ckpt = None
if uploaded_ckpt is not None:
    model, ckpt = get_uploaded_model(uploaded_ckpt.getvalue())
elif choice is not None:
    path = checkpoints[choice]
    model, ckpt = get_model(str(path), path.stat().st_mtime)
no_model = model is None

with st.sidebar:
    st.markdown("### Heatmap")
    if no_model:
        st.markdown("<p class='note'>These settings unlock once a model is loaded.</p>",
                    unsafe_allow_html=True)
    alpha = st.slider("Overlay strength", 0.0, 1.0, 0.45, 0.05, disabled=no_model)
    cmap = st.selectbox("Colour map", ["jet", "inferno", "viridis", "magma"], index=0, disabled=no_model)
    top_k = st.slider("Classes to show", 3, 10, 5, disabled=no_model)
    explain_k = st.slider("Heatmaps for top classes", 1, 4, 3, disabled=no_model,
                          help="Grad-CAM answers 'where is the evidence for this class?' — compare classes.")
    st.markdown(
        "<p class='note'>Grad-CAM weights the last convolutional feature maps by the gradient of the "
        "class score, so warm regions are the pixels that pushed the model towards that class.</p>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p class='note'><a href='https://github.com/hima1323/cifar10-classifier'>Source on GitHub</a>"
        " · <a href='https://github.com/hima1323/cifar10-classifier/blob/main/MODEL_CARD.md'>Model card</a></p>",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------------------------
st.markdown(
    "<div class='hero'><h1>CIFAR-10 classifier, explained</h1>"
    "<p>Upload a photo of a plane, car, bird, cat, deer, dog, frog, horse, ship or truck. "
    "A ResNet-18 trained on CIFAR-10 predicts the class, and Grad-CAM shows which part of the "
    "image drove the decision.</p></div>",
    unsafe_allow_html=True,
)
if ckpt is not None:
    st.markdown(model_chips(ckpt), unsafe_allow_html=True)

if model is None:
    steps = [
        ("1", "Upload a photo", "Any JPG or PNG. It is resized to 32×32, the size the model was trained on."),
        ("2", "ResNet-18 predicts", "A probability for each of the ten classes, with a warning when it is unsure."),
        ("3", "Grad-CAM explains", "A heatmap of the pixels that pushed the score up, for each top class."),
    ]
    st.markdown(
        "<div class='steps'>"
        + "".join(
            f"<div class='step'><span class='num'>{n}</span><b>{t}</b><p>{d}</p></div>" for n, t, d in steps
        )
        + "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div class='empty'><h3>No trained model loaded yet</h3>"
        "<p>The app is ready, but it needs weights to predict. Train on a GPU (about 15 minutes), "
        "then commit the exported file to <code>weights/</code> or upload a <code>.pt</code> "
        "file in the sidebar.</p>"
        "<p class='card-label' style='margin-top:.9rem'>Classes it recognises</p>"
        "<div class='chips'>"
        + "".join(f"<span class='chip'>{c}</span>" for c in CIFAR10_CLASSES)
        + "</div></div>",
        unsafe_allow_html=True,
    )
    st.markdown("<p class='card-label' style='margin-top:1.2rem'>Train, evaluate and export</p>",
                unsafe_allow_html=True)
    st.code(
        "python -m cifar10cls.train --config configs/resnet18.yaml\n"
        "python -m cifar10cls.evaluate \\\n"
        "    --checkpoint runs/resnet18/best.pt --out docs/figures\n"
        "python scripts/export_weights.py \\\n"
        "    runs/resnet18/best.pt weights/resnet18_cifar10.pt \\\n"
        "    --metrics docs/figures/metrics.json",
        language="bash",
    )
    st.stop()

# ---------------------------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------------------------
ASSETS = Path(__file__).resolve().parent / "assets"
EXAMPLES = {"Chelsea the cat": ASSETS / "cat_chelsea.jpg"}


@st.cache_resource(show_spinner=False)
def cifar_test_set():
    """The CIFAR-10 test split, if it has already been downloaded to data/ (never downloads)."""
    try:
        from torchvision import datasets

        return datasets.CIFAR10(str(ROOT / "data"), train=False, download=False)
    except Exception:  # noqa: BLE001 - not downloaded
        return None


src_col, opt_col = st.columns([2, 1], gap="large")
with src_col:
    upload = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "webp", "bmp"])
with opt_col:
    sources = ["Example photo"] + (["Random CIFAR-10 test image"] if cifar_test_set() is not None else [])
    source = st.radio("No image to hand?", sources, index=0, disabled=upload is not None)
    if source == "Random CIFAR-10 test image" and upload is None:
        if st.button("Draw another") or "cifar_idx" not in st.session_state:
            st.session_state.cifar_idx = int(np.random.randint(len(cifar_test_set())))

true_label = None
if upload is not None:
    try:
        pil = Image.open(io.BytesIO(upload.getvalue())).convert("RGB")
    except Exception:  # noqa: BLE001
        st.error("That file could not be read as an image. Try a PNG or JPEG.")
        st.stop()
elif source == "Random CIFAR-10 test image":
    pil, label = cifar_test_set()[st.session_state.cifar_idx]
    true_label = CIFAR10_CLASSES[label]
else:
    pil = Image.open(EXAMPLES["Chelsea the cat"]).convert("RGB")

temperature = float(ckpt.get("temperature") or 1.0)
res = explain_image(model, pil, "cpu", display_size=256, temperature=temperature)
probs = res["probs"]
order = np.argsort(-probs)

left, mid, right = st.columns([1, 1, 1.1], gap="large")
with left:
    st.markdown("<p class='card-label'>Input</p>", unsafe_allow_html=True)
    st.image(to_image(res["image"]), width="stretch")
with mid:
    st.markdown("<p class='card-label'>Grad-CAM</p>", unsafe_allow_html=True)
    st.image(to_image(blend(res["image"], res["heatmap"], alpha, cmap)), width="stretch")
with right:
    top = int(order[0])
    margin = float(probs[order[0]] - probs[order[1]])
    certainty = "confident" if probs[top] > 0.8 else "fairly sure" if probs[top] > 0.5 else "unsure"
    st.markdown(
        f"<div class='verdict'><div class='card-label'>Prediction</div>"
        f"<div class='cls'>{CIFAR10_CLASSES[top]}</div>"
        f"<div class='conf'>{probs[top] * 100:.1f}% · {certainty} · "
        f"{margin * 100:.0f} points ahead of {CIFAR10_CLASSES[int(order[1])]}</div>"
        + (f"<div class='conf'>True label: <b>{true_label}</b> "
           f"{'✓' if true_label == CIFAR10_CLASSES[top] else '✗'}</div>" if true_label else "")
        + "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(prob_bars(probs, top_k), unsafe_allow_html=True)
    spread = normalised_entropy(probs)
    if spread > 0.6:
        st.markdown(
            "<p class='note warn'>The probability is spread across many classes, which often means "
            "the photo isn't one of the ten CIFAR-10 classes. The model has to pick one anyway.</p>",
            unsafe_allow_html=True,
        )

if explain_k > 1:
    st.markdown("#### Where is the evidence for each class?")
    cols = st.columns(explain_k)
    for col, cls in zip(cols, order[:explain_k], strict=True):
        r = explain_image(model, pil, "cpu", target=int(cls), display_size=256,
                          temperature=temperature)
        with col:
            st.image(to_image(blend(r["image"], r["heatmap"], alpha, cmap)), width="stretch",
                     caption=f"{CIFAR10_CLASSES[int(cls)]} · {probs[int(cls)] * 100:.1f}%")

with st.expander("What the model actually sees (32 × 32)"):
    c1, c2 = st.columns(2)
    small = to_image(res["image"]).resize((32, 32), Image.BICUBIC)
    c1.image(small.resize((256, 256), Image.NEAREST), caption="Input after resizing to 32 × 32",
             width="stretch")
    c2.image(to_image(blend(np.asarray(small, dtype=np.float32) / 255, res["cam"], alpha, cmap))
             .resize((256, 256), Image.NEAREST), caption="Raw 32 × 32 Grad-CAM",
             width="stretch")
    st.markdown(
        "<p class='note'>CIFAR-10 images are tiny, so every upload is shrunk to 32 × 32 before the "
        "model sees it. Photos far from the ten classes still get one of the ten labels.</p>",
        unsafe_allow_html=True,
    )
