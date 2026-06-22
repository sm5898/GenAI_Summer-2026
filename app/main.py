from fastapi import FastAPI, File, UploadFile
import spacy
import torch

from PIL import Image
from torchvision import transforms

from app.models.Assignment2_1_cnn import CNN

app = FastAPI()

# Load SpaCy model
nlp = spacy.load("en_core_web_lg")

# CIFAR10 classes
classes = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck"
]

# Load trained CNN model
cnn_model = CNN()

cnn_model.load_state_dict(
    torch.load(
        "cifar10_model.pth",
        map_location=torch.device("cpu")
    )
)

cnn_model.eval()

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])


@app.get("/")
def read_root():
    return {
        "message": "Hello, FastAPI with UV!"
    }


def calculate_embedding(input_word):
    word = nlp(input_word)
    return word.vector


@app.get("/embedding")
def get_embedding(word: str):
    embedding = calculate_embedding(word)

    return {
        "word": word,
        "embedding": embedding.tolist()
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image = Image.open(file.file).convert("RGB")

    image = transform(image)

    image = image.unsqueeze(0)

    with torch.no_grad():
        outputs = cnn_model(image)

        prediction = torch.argmax(
            outputs,
            dim=1
        ).item()

    return {
        "predicted_class": classes[prediction]
    }