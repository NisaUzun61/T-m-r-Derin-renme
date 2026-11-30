
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

st.set_page_config(page_title="Beyin MR Tümör Tespiti", layout="centered")
st.title("Derin Öğrenme Tabanlı Beyin MR Analiz Sistemi")
st.write("Beyin MR görüntüsünü yükleyerek tümör türünü veya sağlıklı durumunu tespit edebilirsiniz.")

@st.cache_resource
def model_yukle():
    with open("siniflar.txt", "r", encoding="utf-8") as f:
        siniflar = [satir.strip() for satir in f.readlines()]
        
    model = models.resnet18()
    model.fc = nn.Linear(model.fc.in_features, len(siniflar))
    model.load_state_dict(torch.load("beyin_modeli.pth", map_location="cpu"))
    model.eval()
    return model, siniflar

model, class_names = model_yukle()

secim = st.radio("Görüntü Kaynağı Seçin:", ("Bilgisayardan MR Görüntüsü Yükle", "Kameradan Görüntü Al"))

if secim == "Bilgisayardan MR Görüntüsü Yükle":
    dosya = st.file_uploader("Bir MR görüntüsü seçin...", type=["jpg", "jpeg", "png"])
else:
    dosya = st.camera_input("Kameradan görüntü alın")

if dosya is not None:
    resim = Image.open(dosya).convert("RGB")
    st.image(resim, caption="Analiz Edilen MR Görüntüsü", use_container_width=True)
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    girdi = transform(resim).unsqueeze(0)
    with torch.no_grad():
        cikti = model(girdi)
        olasiliklar = torch.nn.functional.softmax(cikti[0], dim=0)
        oran, indeks = torch.max(olasiliklar, 0)
        
    st.success(f"**Tespit Edilen Durum:** {class_names[indeks].upper()}")
    st.info(f"**Model Güven Oranı:** %{oran.item()*100:.2f}")
