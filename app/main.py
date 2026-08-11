import io
import os

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import spacy
import torch

from PIL import Image
from torchvision import transforms
from transformers import GPT2LMHeadModel, GPT2Tokenizer

from app.models.Assignment2_1_cnn import CNN
from app.models.Assignment3_gan import Generator
from Assignment4.models.diffusion_model import GaussianDiffusion, SimpleUNet
from Assignment4.models.energy_model import EnergyModel, sample_langevin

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

# Assignment 4: Energy-Based Model and Diffusion model generation.
# Unlike the models above, these checkpoints are trained separately by the
# student (see Assignment4/train_energy_model.py and
# Assignment4/train_diffusion_model.py) and may not exist yet, so they are
# loaded lazily on first request instead of at startup.
ENERGY_MODEL_PATH = "Assignment4/models/energy_model.pt"
DIFFUSION_MODEL_PATH = "Assignment4/models/diffusion_model.pt"
DIFFUSION_TIMESTEPS = 500  # must match train_diffusion_model.py's --timesteps

# Assignment 5: GPT-2 fine-tuned on SQuAD for question-answering text
# generation. Same lazy-loading story as the energy/diffusion models above:
# trained separately (see Assignment5/train_gpt2_squad.py) and may not
# exist yet.
TEXT_GENERATION_MODEL_PATH = "Assignment5/models/gpt2-squad-formatted"

_energy_model = None
_diffusion_model = None
_diffusion_process = None
_text_generation_model = None
_text_generation_tokenizer = None


class EnergyGenerationRequest(BaseModel):
    steps: int = 60
    step_size: float = 10.0
    seed: int | None = None


class DiffusionGenerationRequest(BaseModel):
    seed: int | None = None


class TextGenerationRequest(BaseModel):
    question: str
    context: str
    max_new_tokens: int = 60


def get_energy_model():
    global _energy_model

    if _energy_model is None:
        if not os.path.exists(ENERGY_MODEL_PATH):
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Energy model checkpoint not found at {ENERGY_MODEL_PATH}. "
                    "Train it first with `python Assignment4/train_energy_model.py`."
                )
            )

        model = EnergyModel()
        model.load_state_dict(
            torch.load(ENERGY_MODEL_PATH, map_location=torch.device("cpu"))
        )
        model.eval()
        _energy_model = model

    return _energy_model


def get_diffusion_model():
    global _diffusion_model, _diffusion_process

    if _diffusion_model is None:
        if not os.path.exists(DIFFUSION_MODEL_PATH):
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Diffusion model checkpoint not found at {DIFFUSION_MODEL_PATH}. "
                    "Train it first with `python Assignment4/train_diffusion_model.py`."
                )
            )

        model = SimpleUNet()
        model.load_state_dict(
            torch.load(DIFFUSION_MODEL_PATH, map_location=torch.device("cpu"))
        )
        model.eval()
        _diffusion_model = model
        _diffusion_process = GaussianDiffusion(
            timesteps=DIFFUSION_TIMESTEPS,
            device=torch.device("cpu")
        )

    return _diffusion_model, _diffusion_process


def get_text_generation_model():
    global _text_generation_model, _text_generation_tokenizer

    if _text_generation_model is None:
        if not os.path.exists(TEXT_GENERATION_MODEL_PATH):
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Text generation model checkpoint not found at {TEXT_GENERATION_MODEL_PATH}. "
                    "Train it first with `python Assignment5/train_gpt2_squad.py`."
                )
            )

        tokenizer = GPT2Tokenizer.from_pretrained(TEXT_GENERATION_MODEL_PATH)
        model = GPT2LMHeadModel.from_pretrained(TEXT_GENERATION_MODEL_PATH)
        model.eval()
        _text_generation_model = model
        _text_generation_tokenizer = tokenizer

    return _text_generation_model, _text_generation_tokenizer


def image_tensor_to_png_response(image_tensor):
    # Undo the [-1, 1] normalization used by both generative models back
    # to [0, 255] pixel values, matching the /generate-digit convention.
    image = (image_tensor.clamp(-1, 1) + 1) / 2 * 255
    image = image.byte().permute(1, 2, 0).cpu().numpy()  # CHW -> HWC for PIL

    pil_image = Image.fromarray(image, mode="RGB")

    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG")
    buffer.seek(0)

    return StreamingResponse(buffer, media_type="image/png")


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


# Assignment 4: Generating a CIFAR-10-like image with the trained
# Energy-Based Model, via Langevin (SGLD) sampling starting from noise.
@app.post("/generate/energy")
def generate_energy_image(request: EnergyGenerationRequest = EnergyGenerationRequest()):
    model = get_energy_model()

    if request.seed is not None:
        torch.manual_seed(request.seed)

    try:
        x_init = torch.rand(1, 3, 32, 32) * 2 - 1  # start from uniform noise in [-1, 1]

        generated = sample_langevin(
            model,
            x_init,
            steps=request.steps,
            step_size=request.step_size
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Energy sampling failed: {exc}")

    return image_tensor_to_png_response(generated.squeeze(0))


# Assignment 4: Generating a CIFAR-10-like image with the trained
# diffusion model, via the full reverse denoising loop starting from noise.
@app.post("/generate/diffusion")
def generate_diffusion_image(request: DiffusionGenerationRequest = DiffusionGenerationRequest()):
    model, diffusion = get_diffusion_model()

    if request.seed is not None:
        torch.manual_seed(request.seed)

    try:
        generated = diffusion.sample(
            model,
            shape=(1, 3, 32, 32),
            device=torch.device("cpu")
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Diffusion sampling failed: {exc}")

    return image_tensor_to_png_response(generated.squeeze(0))


# Assignment 5: Generating an answer with GPT-2 fine-tuned on SQuAD,
# formatted with the same "Question / Context / Answer" prompt used
# during training (see Assignment5/train_gpt2_squad.py).
@app.post("/generate-answer")
def generate_answer(request: TextGenerationRequest):
    model, tokenizer = get_text_generation_model()

    prompt = f"Question: {request.question}\nContext: {request.context}\nAnswer:"

    inputs = tokenizer(prompt, return_tensors="pt")

    try:
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=request.max_new_tokens,
                do_sample=False,
                no_repeat_ngram_size=2,
                pad_token_id=tokenizer.eos_token_id
            )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Text generation failed: {exc}")

    generated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    answer = generated_text.split("Answer:", 1)[-1].strip()

    return {"answer": answer}