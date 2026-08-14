from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse
from PIL import Image
import io

import torch
import torch.nn as nn
from torchvision import transforms


# ---------------------------------------------------------
# 1. CNN model architecture
#    This architecture must match the model used for
#    training mnist_cnn_pytorch.pth.
# ---------------------------------------------------------
class MNIST_CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# ---------------------------------------------------------
# 2. Application and device
# ---------------------------------------------------------
app = FastAPI(
    title="MNIST PyTorch CNN API",
    description="FastAPI application for handwritten digit prediction.",
    version="1.0.0"
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = "mnist_cnn_pytorch.pth"

# ---------------------------------------------------------
# 3. Load trained model
# ---------------------------------------------------------
model = MNIST_CNN().to(device)

try:
    state_dict = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )
    model.load_state_dict(state_dict)
except TypeError:
    # Compatibility with older PyTorch versions
    state_dict = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state_dict)
except FileNotFoundError:
    raise RuntimeError(
        f"Model file '{MODEL_PATH}' was not found. "
        "Place it in the same directory as app.py."
    )

model.eval()


# ---------------------------------------------------------
# 4. MNIST preprocessing
# ---------------------------------------------------------
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])


# ---------------------------------------------------------
# 5. Home page
# ---------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def home():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>MNIST CNN Prediction</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                max-width: 700px;
                margin: 50px auto;
                padding: 20px;
            }
            h1 { color: #333; }
            .box {
                padding: 25px;
                border: 1px solid #ddd;
                border-radius: 10px;
                background: #f8f8f8;
            }
            button {
                padding: 10px 20px;
                cursor: pointer;
            }
        </style>
    </head>
    <body>
        <h1>MNIST PyTorch CNN</h1>
        <div class="box">
            <p>Upload an image of a handwritten digit (0-9).</p>
            <form action="/predict" method="post" enctype="multipart/form-data">
                <input type="file" name="file" accept="image/*" required>
                <br><br>
                <button type="submit">Predict Digit</button>
            </form>
            <p><a href="/docs">Open API documentation</a></p>
        </div>
    </body>
    </html>
    """


# ---------------------------------------------------------
# 6. Prediction endpoint
# ---------------------------------------------------------
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image file."
        )

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("L")
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Unable to read the uploaded image."
        )

    # Apply the same preprocessing used for MNIST
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image_tensor)
        probabilities = torch.softmax(output, dim=1)
        predicted_digit = int(torch.argmax(probabilities, dim=1).item())

    confidence = float(probabilities[0, predicted_digit].item())

    all_probabilities = {
        str(digit): round(float(probabilities[0, digit].item()), 6)
        for digit in range(10)
    }

    return {
        "filename": file.filename,
        "predicted_digit": predicted_digit,
        "confidence": round(confidence, 4),
        "probabilities": all_probabilities
    }


# ---------------------------------------------------------
# 7. Health check
# ---------------------------------------------------------
@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "model": MODEL_PATH,
        "device": str(device)
    }
