from fastapi import FastAPI, File, UploadFile
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms
import io

app = FastAPI()

# ============================================
# Device
# ============================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ============================================
# Load Model
# ============================================

model = models.resnet18(weights=None)

model.fc = nn.Linear(
    model.fc.in_features,
    2
)

model.load_state_dict(
    torch.load(
        "pneumonia_classifier.pth",
        map_location=device
    )
)

model = model.to(device)

model.eval()

# ============================================
# Image Transform
# ============================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ============================================
# Labels
# ============================================

classes = {
    0: "NORMAL",
    1: "PNEUMONIA"
}

# ============================================
# Health Check
# ============================================

@app.get("/")
def home():
    return {"message": "Pneumonia Prediction API Running"}

# ============================================
# Prediction API
# ============================================

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # Read uploaded image
    image_bytes = await file.read()

    image = Image.open(
        io.BytesIO(image_bytes)
    ).convert("RGB")

    # Preprocess
    image_tensor = transform(image)

    image_tensor = image_tensor.unsqueeze(0)

    image_tensor = image_tensor.to(device)

    # Prediction
    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidence, predicted = torch.max(
            probabilities,
            1
        )

    predicted_class = classes[predicted.item()]

    return {
        "prediction": predicted_class,
        "confidence": round(
            confidence.item() * 100,
            2
        )
    }