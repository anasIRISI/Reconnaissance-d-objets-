"""Frontend for trained COIL-100 classifiers."""

# Resolve local imports even when Streamlit is launched outside the project.
import hashlib
import io
import json
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

from src.explainability.gradcam import GradCAM
from src.models.architectures import MODEL_NAMES, build_model

st.set_page_config(
    page_title="COIL Vision · Reconnaissance d’objets", page_icon="🔎", layout="wide"
)
LABELS = {
    "custom_cnn": "Custom CNN",
    "lenet5": "LeNet-5",
    "alexnet": "AlexNet",
    "vgg16": "VGG-16",
    "resnet18": "ResNet-18",
    "resnet50": "ResNet-50",
    "densenet121": "DenseNet-121",
    "mobilenet_v3": "MobileNet V3",
    "efficientnet_b0": "EfficientNet B0",
}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PIPELINE = transforms.Compose(
    [
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ]
)


def percentage(value):
    return f"{value * 100:.2f} %".replace(".", ",")


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


@st.cache_resource(show_spinner=False)
def load_model(name, checkpoint_version):
    # The version invalidates this cache after retraining.
    checkpoint = ROOT / "checkpoints" / name / "best.pt"
    model = build_model(name).to(DEVICE)
    state = torch.load(checkpoint, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state.get("model", state))
    model.eval()
    # Grad-CAM temporarily adds hooks and gradients to this shared model.
    return model, threading.Lock()


def image_tensor(image_bytes):
    with Image.open(io.BytesIO(image_bytes)) as image:
        return PIPELINE(image.convert("RGB")).unsqueeze(0).to(DEVICE)


def predict(image_bytes, name, version):
    model, lock = load_model(name, version)
    with lock, torch.inference_mode():
        scores, indices = model(image_tensor(image_bytes)).softmax(1)[0].topk(5)
    return [
        {"object_id": index + 1, "confidence": score}
        for index, score in zip(indices.cpu().tolist(), scores.cpu().tolist())
    ]


@st.cache_data(show_spinner=False, max_entries=8)
def explain(image_bytes, name, version, object_id):
    model, lock = load_model(name, version)
    if name.startswith("resnet"):
        target = model.layer4[-1]
    elif name == "densenet121":
        target = model.features.denseblock4
    else:
        target = model.features[-1]
    with lock, torch.enable_grad():
        interpreter = GradCAM(model, target)
        try:
            heatmap = interpreter(image_tensor(image_bytes), object_id - 1)
            heatmap = heatmap[0, 0].detach().cpu().numpy()
        finally:
            interpreter.close()
            model.zero_grad(set_to_none=True)
    with Image.open(io.BytesIO(image_bytes)) as image:
        base = np.asarray(image.convert("RGB").resize((128, 128))) / 255.0
    colors = plt.get_cmap("jet")(heatmap)[..., :3]
    return np.clip(0.55 * base + 0.45 * colors, 0, 1)


def find_image(object_id, angle):
    filename = f"obj{object_id}__{angle}.png"
    for folder in ("data/raw/coil-100", "coil-100/coil-100", "coil-100", "data/raw"):
        path = ROOT / folder / filename
        if path.is_file():
            return path
    return next((ROOT / "data/raw").rglob(filename), None)


with st.sidebar:
    st.title("🔎 COIL Vision")
    st.caption("Reconnaissance d’objets · COIL-100")
    st.divider()
    model_name = st.selectbox("Modèle", MODEL_NAMES, format_func=LABELS.get)
    checkpoint = ROOT / "checkpoints" / model_name / "best.pt"
    version = checkpoint.stat().st_mtime_ns if checkpoint.is_file() else None
    if version is not None:
        st.success("Modèle entraîné disponible")
    else:
        st.warning("Modèle non entraîné")
    st.caption(f"Calcul : {'GPU · CUDA' if DEVICE == 'cuda' else 'CPU'}")
    st.divider()
    st.markdown("**100 objets connus**")
    st.caption("Images en couleur · 128 × 128 pixels · 72 angles par objet")
    st.info(
        "Le modèle reconnaît les objets COIL-100. Une photo extérieure au dataset peut "
        "recevoir une prédiction incorrecte, même avec un score élevé."
    )

st.caption("VISION PAR ORDINATEUR")
st.title("Un objet, une image, une prédiction.")
st.write(
    "Explore le dataset ou importe une image pour identifier l’objet et comprendre le résultat."
)
recognition_tab, training_tab = st.tabs(["Reconnaissance", "Entraînement"])

with recognition_tab:
    left, right = st.columns([1.05, 1], gap="large")
    image_bytes = None
    expected_id = None
    with left:
        st.subheader("1. Choisir une image")
        source = st.radio(
            "Source de l’image", ["Dataset COIL-100", "Importer une image"], horizontal=True
        )
        if source == "Dataset COIL-100":
            object_col, angle_col = st.columns(2)
            with object_col:
                expected_id = st.number_input("Objet", 1, 100, 16)
            with angle_col:
                angle = st.select_slider("Angle de vue", list(range(0, 360, 5)), value=30)
            path = find_image(expected_id, angle)
            if path:
                image_bytes = path.read_bytes()
                caption = f"Objet {expected_id} · angle {angle}° · {path.name}"
            else:
                st.info("Dataset local indisponible. Tu peux importer une image.")
        else:
            uploaded = st.file_uploader("Choisir une image", type=["png", "jpg", "jpeg"])
            if uploaded is not None:
                image_bytes = uploaded.getvalue()
                caption = uploaded.name
        if image_bytes is not None:
            try:
                with Image.open(io.BytesIO(image_bytes)) as image:
                    preview = image.convert("RGB")
                st.image(preview, caption=caption, width=320)
            except (OSError, ValueError):
                st.error("Ce fichier est illisible. Choisis une image PNG ou JPEG valide.")
                image_bytes = None
        signature = (
            model_name,
            version,
            hashlib.sha256(image_bytes).hexdigest() if image_bytes is not None else None,
        )
        if version is None:
            st.warning(f"Entraîne {LABELS[model_name]} avant de lancer une reconnaissance.")
        if st.button(
            "Reconnaître l’objet", type="primary", disabled=image_bytes is None or version is None
        ):
            try:
                with st.spinner("Reconnaissance en cours…"):
                    top5 = predict(image_bytes, model_name, version)
                st.session_state.recognition = {"signature": signature, "top5": top5}
            except (OSError, RuntimeError, ValueError) as error:
                st.session_state.pop("recognition", None)
                st.error(f"Impossible d’utiliser ce modèle : {error}")
    with right:
        st.subheader("2. Résultat de la reconnaissance")
        result = st.session_state.get("recognition")
        if result is not None and result["signature"] == signature:
            top5 = result["top5"]
            winner = top5[0]
            class_col, confidence_col = st.columns(2)
            class_col.metric("Objet prédit", f"Objet {winner['object_id']}")
            confidence_col.metric("Confiance", percentage(winner["confidence"]))
            if expected_id is not None:
                if expected_id == winner["object_id"]:
                    st.success(f"Prédiction correcte : l’image représente l’objet {expected_id}.")
                else:
                    st.warning(
                        f"L’objet attendu est {expected_id}. "
                        f"Le modèle a prédit l’objet {winner['object_id']}."
                    )
            st.caption("Les cinq classes les plus probables")
            st.dataframe(
                pd.DataFrame(
                    {
                        "Classe": [f"Objet {item['object_id']}" for item in top5],
                        "Confiance (%)": [100 * item["confidence"] for item in top5],
                    }
                ),
                hide_index=True,
                width="stretch",
                column_config={
                    "Confiance (%)": st.column_config.ProgressColumn(
                        min_value=0, max_value=100, format="%.2f %%"
                    )
                },
            )
            st.caption(
                "La confiance concerne cette image ; elle ne mesure pas "
                "la précision globale du modèle."
            )
            if st.toggle("Afficher les zones importantes · Grad-CAM"):
                try:
                    with st.spinner("Calcul de l’explication visuelle…"):
                        overlay = explain(image_bytes, model_name, version, winner["object_id"])
                    st.image(
                        overlay,
                        caption="Grad-CAM · zones contribuant à la classe prédite",
                        width=320,
                    )
                except (OSError, RuntimeError, ValueError) as error:
                    st.error(f"L’explication visuelle n’est pas disponible : {error}")
        else:
            st.info("Choisis une image, puis clique sur « Reconnaître l’objet ».")

with training_tab:
    st.subheader(f"Entraînement · {LABELS[model_name]}")
    history = read_json(ROOT / "checkpoints" / model_name / "history.json")
    if isinstance(history, list) and history:
        frame = pd.DataFrame(history).set_index("epoch")
        epochs_col, accuracy_col = st.columns(2)
        epochs_col.metric("Époques exécutées", len(history))
        accuracy_col.metric(
            "Meilleure accuracy de validation", percentage(frame.val_accuracy.max())
        )
        st.caption("Courbes issues de l’historique d’entraînement local du modèle sélectionné.")
        accuracy, loss = st.columns(2)
        with accuracy:
            st.markdown("**Accuracy**")
            st.line_chart(
                frame[["train_accuracy", "val_accuracy"]].rename(
                    columns={"train_accuracy": "Entraînement", "val_accuracy": "Validation"}
                )
            )
        with loss:
            st.markdown("**Perte**")
            st.line_chart(
                frame[["train_loss", "val_loss"]].rename(
                    columns={"train_loss": "Entraînement", "val_loss": "Validation"}
                )
            )
    else:
        st.info("Aucun historique d’entraînement local pour ce modèle.")
