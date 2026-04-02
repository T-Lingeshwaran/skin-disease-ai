import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

# -------------------------------
# DEVICE SETUP
# -------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------------
# LOAD MODEL
# -------------------------------
@st.cache_resource
def load_model():
    model = models.resnet50(pretrained=False)

    # same architecture as training
    for name, param in model.named_parameters():
        if "layer4" in name or "fc" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

    model.fc = nn.Linear(model.fc.in_features, 7)

    model.load_state_dict(torch.load("skin_model.pth", map_location=device))
    model = model.to(device)
    model.eval()

    return model

model = load_model()

# -------------------------------
# LABELS
# -------------------------------
label_names = {
    0: "Nevus",
    1: "Melanoma",
    2: "Basal Cell Carcinoma",
    3: "Actinic Keratosis",
    4: "Benign Keratosis",
    5: "Dermatofibroma",
    6: "Vascular Lesion"
}

# -------------------------------
# IMAGE TRANSFORM
# -------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# -------------------------------
# UI DESIGN
# -------------------------------
st.set_page_config(page_title="Skin Disease AI", layout="centered")

st.title("🧠 Skin Disease Detection AI")
st.write("Upload a skin image and the model will predict the condition.")

# -------------------------------
# FILE UPLOAD
# -------------------------------
uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_column_width=True)

    # preprocess
    img = transform(image).unsqueeze(0).to(device)

    # prediction
    with torch.no_grad():
        outputs = model(img)
        probs = torch.softmax(outputs, dim=1)

        confidence, pred = torch.max(probs, 1)

    predicted_class = pred.item()
    confidence_score = confidence.item()

    # -------------------------------
    # OUTPUT
    # -------------------------------
    st.subheader(f"Prediction: {label_names[predicted_class]}")
    st.write("### Confidence")
    st.progress(float(confidence_score))
    st.write(f"{confidence_score*100:.2f}%")

    # -------------------------------
    # TOP 3 PREDICTIONS (BONUS 🔥)
    # -------------------------------
    st.write("### Top 3 Predictions:")
    top3_prob, top3_idx = torch.topk(probs, 3)
    for i in range(3):
        label = label_names[top3_idx[0][i].item()]
        prob = top3_prob[0][i].item()

        st.write(label)
        st.progress(float(prob))
        st.write(f"{prob*100:.2f}%")