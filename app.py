import os
import gdown
import streamlit as st
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
import numpy as np
import pandas as pd
import cv2
from PIL import Image

st.set_page_config(page_title="Bitki Hastalığı Sınıflandırıcı — Bitirme Projesi", layout="wide")

device = torch.device("cpu")

MODEL_FILES = {
    "baseline.pth": "1RUOMd2vUQPZXk7O8FmSbDIzPx0gsKfIF",
    "strong_aug.pth": "1UwT6LdQ3GJjMmxoiv54Bn6UpbeNtvKZf",
    "final_tuned.pth": "11PQ2v-m-svmYV8THA6NzstiexmIVByH_",
}

CLASS_NAMES = [
    "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus",
    "Tomato__Tomato_mosaic_virus",
    "Tomato_healthy",
]
NUM_CLASSES = len(CLASS_NAMES)

TR_LABELS = {
    "Pepper__bell___Bacterial_spot": "Biber — Bakteriyel Leke",
    "Pepper__bell___healthy": "Biber — Sağlıklı",
    "Potato___Early_blight": "Patates — Erken Yanıklık",
    "Potato___Late_blight": "Patates — Geç Yanıklık",
    "Tomato_Bacterial_spot": "Domates — Bakteriyel Leke",
    "Tomato_Early_blight": "Domates — Erken Yanıklık",
    "Tomato_Late_blight": "Domates — Geç Yanıklık",
    "Tomato_Leaf_Mold": "Domates — Yaprak Küfü",
    "Tomato_Septoria_leaf_spot": "Domates — Septoria Yaprak Lekesi",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "Domates — Sarı Yaprak Kıvırcıklık Virüsü",
    "Tomato__Tomato_mosaic_virus": "Domates — Mozaik Virüsü",
    "Tomato_healthy": "Domates — Sağlıklı",
}

DISEASE_INFO = {
    "Biber — Bakteriyel Leke": "Bakteriyel kaynaklıdır. Yapraklarda su emmiş koyu lekeler görülür. Bakır içerikli fungisitler ve hastalıklı yaprakların budanması önerilir.",
    "Biber — Sağlıklı": "Hastalık belirtisi yok. Düzenli sulama ve dengeli gübreleme ile korunabilir.",
    "Patates — Erken Yanıklık": "Alternaria solani mantarından kaynaklanır. İç içe halkalı (hedef tahtası) kahverengi lekeler yapar. Koruyucu fungisit ve ürün rotasyonu önerilir.",
    "Patates — Geç Yanıklık": "Phytophthora infestans kaynaklıdır. Hızlı yayılır, nemli havada artar. Erken müdahale ve sistemik fungisit gerektirir.",
    "Domates — Bakteriyel Leke": "Küçük, koyu kahverengi/siyah lekeler oluşturur. Üstten sulamadan kaçınılmalı, tohum/fide hijyenine dikkat edilmelidir.",
    "Domates — Erken Yanıklık": "Yaşlı alt yapraklarda halkalı kahverengi lekelerle başlar. Alt yaprakların temizlenmesi ve havalandırma önemlidir.",
    "Domates — Geç Yanıklık": "Yapraklarda hızla büyüyen grimsi/kahverengi ıslak lekeler yapar. Nem kontrolü ve hızlı ilaçlama şarttır.",
    "Domates — Yaprak Küfü": "Yüksek nemde yaprak altında kadifemsi küf tabakası oluşur. Sera havalandırmasını artırmak en etkili yöntemdir.",
    "Domates — Septoria Yaprak Lekesi": "Çok sayıda küçük, ortası açık gri çevresi koyu lekeler görülür. Hastalıklı artıklar topraktan uzaklaştırılmalıdır.",
    "Domates — Sarı Yaprak Kıvırcıklık Virüsü": "Beyaz sineklerle taşınır. Yapraklarda sararma ve kıvrılma yapar. Vektör (beyaz sinek) mücadelesi gerekir.",
    "Domates — Mozaik Virüsü": "Açık-koyu yeşil mozaik desenleri oluşturur. Mekanik temasla bulaşır, alet dezenfeksiyonu önemlidir.",
    "Domates — Sağlıklı": "Hastalık belirtisi tespit edilmedi. Rutin bakım ve havalandırma sürdürülmelidir.",
}

eval_tf = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

@st.cache_resource
def load_models():
    for fname, fid in MODEL_FILES.items():
        if not os.path.exists(fname):
            gdown.download(id=fid, output=fname, quiet=False)

    def _build(path):
        m = models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, NUM_CLASSES)
        m.load_state_dict(torch.load(path, map_location=device))
        m.eval()
        return m

    return _build("baseline.pth"), _build("strong_aug.pth"), _build("final_tuned.pth")

with st.spinner("Modeller yükleniyor (ilk açılışta ~15-30 saniye sürebilir)..."):
    m_base, m_aug, m_final = load_models()

def predict_top5(model, pil_img):
    inp = eval_tf(pil_img.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(inp), dim=1)[0].cpu().numpy()
    top5 = probs.argsort()[-5:][::-1]
    return [(TR_LABELS[CLASS_NAMES[i]], float(probs[i])) for i in top5]

def generate_gradcam(model, pil_img):
    target_layer = model.layer4[-1].conv2
    activations, gradients = [], []
    h1 = target_layer.register_forward_hook(lambda m, i, o: activations.append(o.detach()))
    h2 = target_layer.register_full_backward_hook(lambda m, gi, go: gradients.append(go[0].detach()))
    rgb = pil_img.convert("RGB")
    inp = eval_tf(rgb).unsqueeze(0).to(device)
    inp.requires_grad_(True)
    out = model(inp)
    pred_idx = int(out.argmax(dim=1).item())
    conf = float(torch.softmax(out, dim=1)[0, pred_idx].item()) * 100
    model.zero_grad()
    out[0, pred_idx].backward()
    h1.remove()
    h2.remove()
    act, grad = activations[0][0], gradients[0][0]
    weights = grad.mean(dim=(1, 2), keepdim=True)
    cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()
    cam = cv2.resize(cam, rgb.size)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    heatmap = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    overlay = np.uint8(0.55 * np.array(rgb) + 0.45 * heatmap)
    return Image.fromarray(overlay), TR_LABELS[CLASS_NAMES[pred_idx]], conf

st.title("Bitki Hastalıklarının Sınıflandırılması ve Genellenebilirlik Analizi")
st.caption("Model: ResNet-18 (Transfer Learning) | Eğitim: PlantVillage (12 Sınıf) | Test (Alan Dışı): PlantDoc (102 Gerçek Dünya Görseli)")

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Karşılaştırmalı Tahmin (3 Model)",
    "2. Grad-CAM Açıklanabilirlik",
    "3. Ablasyon Sonuçları & Grafikler",
    "4. 12 Sınıf & Hastalık Rehberi",
])

with tab1:
    up = st.file_uploader("Yaprak Görseli Yükleyin", type=["jpg", "jpeg", "png"], key="cmp")
    if up:
        img = Image.open(up)
        st.image(img, width=300)
        c1, c2, c3 = st.columns(3)
        for col, name, mdl in [
            (c1, "Baseline (PD: %27.45)", m_base),
            (c2, "Strong Aug (En İyi - PD: %37.25)", m_aug),
            (c3, "Final Tuned (PD: %32.35)", m_final),
        ]:
            preds = predict_top5(mdl, img)
            col.subheader(name)
            for lbl, p in preds:
                col.write(f"**{lbl}**: %{p*100:.2f}")
                col.progress(p)
        best_lbl, best_p = predict_top5(m_aug, img)[0]
        st.success(f"**Öne Çıkan Tahmin (Strong Aug):** {best_lbl} (%{best_p*100:.2f})")
        st.info(f"**Tarımsal Bilgi & Öneri:** {DISEASE_INFO.get(best_lbl, '')}")

with tab2:
    up_cam = st.file_uploader("Grad-CAM için Yaprak Görseli Yükleyin", type=["jpg", "jpeg", "png"], key="cam")
    choice = st.selectbox("Model Seçin", ["Strong Aug (En İyi - %37.25)", "Baseline (%27.45)", "Final Tuned (%32.35)"])
    if up_cam:
        model_map = {
            "Strong Aug (En İyi - %37.25)": m_aug,
            "Baseline (%27.45)": m_base,
            "Final Tuned (%32.35)": m_final,
        }
        img_cam = Image.open(up_cam)
        overlay, lbl, conf = generate_gradcam(model_map[choice], img_cam)
        col1, col2 = st.columns(2)
        col1.image(img_cam, caption="Orijinal Görsel", use_container_width=True)
        col2.image(overlay, caption=f"Grad-CAM: {lbl} (%{conf:.2f})", use_container_width=True)

with tab3:
    st.subheader("Deney Karşılaştırma Tablosu (Ablation Summary)")
    st.dataframe(pd.read_csv("ablation_summary.csv"), use_container_width=True)
    col1, col2 = st.columns(2)
    col1.image("learning_curves_all.png", caption="Eğitim & Test Eğrileri", use_container_width=True)
    col2.image("confusion_matrix_plantdoc.png", caption="PlantDoc Karmaşıklık Matrisi", use_container_width=True)
    st.image("error_grid_plantdoc.png", caption="Hatalı Sınıflandırılan Örnekler (Error Analysis)", use_container_width=True)

with tab4:
    st.subheader("Modelin Tanıdığı 12 Sınıf ve Temel Tarımsal Öneriler")
    info_df = pd.DataFrame([{"Sınıf (Türkçe)": k, "Hastalık Bilgisi & Öneri": v} for k, v in DISEASE_INFO.items()])
    st.table(info_df)
