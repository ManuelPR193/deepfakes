import streamlit as st
from predict import Predictor

# Inicializar modelo (solo una vez)
@st.cache_resource
def load_model():
    return Predictor()

predictor = load_model()

st.title("🧠 Detector de Imágenes con IA")

st.write("Sube una imagen y el modelo la clasificará")

file = st.file_uploader("Sube una imagen", type=["jpg", "jpeg", "png"])

if file is not None:
    # Guardar imagen temporal
    temp_path = "temp.jpg"
    with open(temp_path, "wb") as f:
        f.write(file.getbuffer())

    st.image(temp_path, caption="Imagen subida", use_container_width=True)

    # Predicción
    result = predictor.predict_image(temp_path)

    st.write("### Resultado:")
    st.write(f"Clase predicha: {result}")