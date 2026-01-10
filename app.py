import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
import pandas as pd
from datetime import datetime
import time
import random
import os
import io
import tempfile
import matplotlib.pyplot as plt

# MAP + REPORT
import folium
from streamlit_folium import st_folium
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader

# ================= CONFIG =================
IMG_SIZE = 256

st.set_page_config(
    page_title="Oil Spill Detection Platform",
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon="🛰️"
)

# ================= UI STYLE =================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Rajdhani', sans-serif;
}

.stApp {
    background: transparent;
}

.stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    background: rgba(10,25,47,0.78);
    z-index: -1;
}

h1, h2, h3 {
    color: #00f2ff !important;
    text-shadow: 0 0 10px rgba(0,242,255,0.6);
}

p, label, span, div {
    color: #e6f1ff !important;
}

[data-testid="stSidebar"] {
    background: rgba(15,32,60,0.85);
    backdrop-filter: blur(12px);
}

.metric-box {
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(0,242,255,0.3);
    padding: 20px;
    border-radius: 14px;
    text-align: center;
    box-shadow: 0 0 20px rgba(0,242,255,0.15);
}

[data-testid="stFileUploaderDropzone"] {
    background: rgba(15,32,60,0.9);
    border: 2px dashed #00f2ff;
}
</style>
""", unsafe_allow_html=True)

# ================= MODEL =================
@st.cache_resource
def load_model():
    if os.path.exists("oil_spill_unet.h5"):
        return tf.keras.models.load_model("oil_spill_unet.h5")
    inp = tf.keras.layers.Input((IMG_SIZE, IMG_SIZE, 3))
    out = tf.keras.layers.Conv2D(1, (1,1), activation='sigmoid')(inp)
    return tf.keras.models.Model(inp, out)

model = load_model()

# ================= SESSION =================
if "history" not in st.session_state:
    st.session_state.history = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "chat" not in st.session_state:
    st.session_state.chat = []

# ================= SIDEBAR =================
st.sidebar.markdown("## 🧭 COMMAND MODULE")
page = st.sidebar.radio("", [
    "📘 Overview",
    "🧪 Detection",
    "📊 Summary",
    "🖼️ Visualization",
    "🌍 Map Monitoring",
    "📈 Analytics",
    "📄 Report",
    "🤖 Oil Spill Assistant",
    "🔌 API Guide"
])
alert_threshold = st.sidebar.slider("🚨 Sensitivity Threshold", 100, 5000, 500, 100)

# ================= CORE LOGIC =================
def run_detection(image):
    img = np.array(image)
    img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE)) / 255.0
    pred = model.predict(np.expand_dims(img_resized, 0), verbose=0)[0]
    mask = (pred > 0.5).astype(np.uint8)
    mask = cv2.resize(mask[:,:,0], (img.shape[1], img.shape[0]))
    overlay = img.copy()
    overlay[mask==1] = [255,0,0]
    pixels = int(np.sum(mask))
    confidence = round(pixels/(img.shape[0]*img.shape[1])*100, 2)
    severity = "🟢 LOW"
    if pixels > alert_threshold*2:
        severity = "🔴 HIGH"
    elif pixels > alert_threshold:
        severity = "🟠 MEDIUM"
    return overlay, mask, pixels, confidence, severity

# ================= CHATBOT FAQ TRAINING =================
FAQ_QA = {
    "What is an oil spill?": "An oil spill is the release of petroleum hydrocarbons into oceans or coastal waters due to accidents or leaks.",
    "How are oil spills detected?": "Oil spills are detected using satellite imagery and AI models that identify dark slick patterns on water.",
    "Which satellites detect oil spills?": "Sentinel-1, Sentinel-2, Landsat, and MODIS satellites are commonly used.",
    "What is SAR imagery?": "Synthetic Aperture Radar (SAR) uses microwave signals and works even at night or in cloudy weather.",
    "Why does oil look dark in SAR images?": "Oil dampens ocean waves, reducing radar backscatter and appearing dark.",
    "What is U-Net?": "U-Net is a convolutional neural network designed for image segmentation.",
    "What does confidence percentage mean?": "It represents how much of the image area is classified as oil spill.",
    "How is severity calculated?": "Severity is based on spill pixel count compared to the alert threshold.",
    "What is a high-risk oil spill?": "A spill exceeding twice the alert threshold is considered high risk.",
    "Can AI make mistakes in detection?": "Yes, look-alikes like low wind areas can sometimes be misclassified.",
    "What happens after detection?": "Authorities are alerted for containment and cleanup operations.",
    "Is this system real-time?": "This platform simulates real-time satellite-based monitoring.",
    "Does weather affect detection?": "Yes, wind and sea conditions influence detection accuracy.",
    "What is spill pixel count?": "It is the number of pixels identified as oil spill by the AI.",
    "Can this system be deployed live?": "Yes, with live satellite feeds and proper infrastructure.",
    "How accurate is AI detection?": "Accuracy depends on training data and image quality, often above 90%.",
    "What environmental damage do oil spills cause?": "They harm marine life, birds, coral reefs, and fisheries.",
    "Can this detect small spills?": "Small spills can be detected if they exceed the sensitivity threshold.",
    "What is the alert threshold?": "It defines the minimum spill size required to trigger alerts.",
    "Is this used by governments?": "Similar AI-based systems are used by coast guards and agencies."
}

# ================= PAGES =================
if page == "📘 Overview":
    st.title("🛢️ ORBITAL OIL SPILL WATCH")
    st.info("AI-Powered Satellite Oil Spill Detection System")
    st.markdown("""
    This platform allows users to upload satellite images and automatically detect oil spills.
    It provides visualizations, maps, analytics, reports, and an AI assistant for frequently asked questions.
    The system uses a U-Net CNN model for image segmentation, highlighting potential spill areas in red overlays.
    Users can adjust sensitivity, track history of detections, and export reports in CSV, Excel, or PDF.
    """)
    
elif page == "🧪 Detection":
    st.title("🧪 Satellite Image Analysis")
    file = st.file_uploader("Upload Satellite Image", ["jpg","png","jpeg"])
    if file:
        img = Image.open(file).convert("RGB")
        with st.spinner("Processing..."):
            time.sleep(1)
            overlay, mask, pixels, conf, sev = run_detection(img)
            st.session_state.last_result = (overlay, mask, pixels, conf, sev, img)
            st.session_state.history.append({
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Pixels": pixels,
                "Confidence": conf,
                "Severity": sev,
                "Image": img
            })
        st.success(f"Done | {sev} | {conf}%")
        st.image(overlay, caption="Overlay Result", use_container_width=True)

elif page == "📊 Summary":
    if st.session_state.last_result:
        _,_,p,c,s,*_ = st.session_state.last_result
        c1,c2,c3 = st.columns(3)
        c1.markdown(f"<div class='metric-box'>Pixels<br>{p}</div>",True)
        c2.markdown(f"<div class='metric-box'>Confidence<br>{c}%</div>",True)
        c3.markdown(f"<div class='metric-box'>Severity<br>{s}</div>",True)

elif page == "🖼️ Visualization":
    if st.session_state.last_result:
        overlay, mask, *_ = st.session_state.last_result
        st.image(overlay, caption="Oil Spill Overlay", use_container_width=True)

elif page == "🌍 Map Monitoring":
    m = folium.Map(location=[13,77], zoom_start=5, tiles="CartoDB dark_matter")
    folium.Marker([13+random.random(),77+random.random()], popup="Spill Detected").add_to(m)
    st_folium(m, width=1200, height=500)

elif page == "📈 Analytics":
    df = pd.DataFrame(st.session_state.history)
    if not df.empty:
        st.line_chart(df.set_index("Time")["Confidence"])

elif page == "📄 Report":
    df = pd.DataFrame(st.session_state.history)
    if not df.empty:
        # CSV
        st.download_button("⬇ CSV", df.drop(columns="Image").to_csv(index=False), "report.csv")
        
        # Excel
        excel_buffer = io.BytesIO()
        df.drop(columns="Image").to_excel(excel_buffer, index=False, engine='openpyxl')
        excel_buffer.seek(0)
        st.download_button("⬇ Excel", excel_buffer, file_name="report.xlsx")
        
        # PDF
        pdf_buffer = io.BytesIO()
        pdf = canvas.Canvas(pdf_buffer, pagesize=A4)
        width, height = A4
        for idx, row in enumerate(st.session_state.history):
            pdf.setFont("Helvetica-Bold", 14)
            pdf.drawString(50, height-50, f"Detection Time: {row['Time']}")
            pdf.drawString(50, height-70, f"Pixels: {row['Pixels']}, Confidence: {row['Confidence']}%, Severity: {row['Severity']}")
            img_pil = row['Image']
            img_temp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
            img_pil.save(img_temp.name)
            pdf.drawImage(ImageReader(img_temp.name), 50, height-350, width=500, height=250)
            pdf.showPage()
            img_temp.close()
        pdf.save()
        pdf_buffer.seek(0)
        st.download_button("⬇ PDF", pdf_buffer, file_name="report.pdf")

elif page == "🤖 Oil Spill Assistant":
    st.title("🤖 Oil Spill Assistant")
    st.markdown("### 📌 Frequently Asked Questions")
    selected_question = st.radio(
        "Select a question or type below:",
        list(FAQ_QA.keys())
    )
    st.info(FAQ_QA[selected_question])
    st.markdown("---")
    st.markdown("### 💬 Ask Manually")
    for msg in st.session_state.chat:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    user_input = st.chat_input("Type a question (or select above)")
    if user_input:
        st.session_state.chat.append({"role":"user","content":user_input})
        answer = "I am trained on oil spill detection. Please ask from the listed questions."
        for q,a in FAQ_QA.items():
            if q.lower() in user_input.lower():
                answer = a
                break
        st.session_state.chat.append({"role":"assistant","content":answer})
        st.chat_message("assistant").markdown(answer)

elif page == "🔌 API Guide":
    st.markdown("""
<pre style="color:black">
POST /predict
{
  "image": "<base64>"
}
</pre>
""", unsafe_allow_html=True)

st.caption("© 2026 | Oil Spill Detection Platform")
    