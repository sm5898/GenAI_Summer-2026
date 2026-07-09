import io

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import StreamingResponse
import spacy
import torch

from PIL import Image
from torchvision import transforms

from app.models.Assignment2_1_cnn import CNN
from app.models.Assignment3_gan import Generator 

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

# Assignment 3: GAN digit generator
NOISE_DIM = 100

# Load trained MNIST GAN generator
gan_generator = Generator(noise_dim=NOISE_DIM)

gan_generator.load_state_dict(
    torch.load(
        "mnist_generator.pth",
        map_location=torch.device("cpu")
    )
)

gan_generator.eval()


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


# Assignment 3: Generating a hand-written digit image using the trained GAN
@app.get("/generate-digit")
def generate_digit():
    noise = torch.randn(1, NOISE_DIM)

    with torch.no_grad():
        generated = gan_generator(noise)

    # Undo the [-1, 1] Tanh output range back to [0, 255] pixel values
    generated = (generated.squeeze(0).squeeze(0) + 1) / 2 * 255
    generated = generated.clamp(0, 255).byte().numpy()

    image = Image.fromarray(generated, mode="L")

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)

    return StreamingResponse(buffer, media_type="image/png")