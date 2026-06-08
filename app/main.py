from fastapi import FastAPI
import spacy

app = FastAPI()

# Load SpaCy model
nlp = spacy.load("en_core_web_lg")

@app.get("/")
def read_root():
    return {"message": "Hello, FastAPI with UV!"}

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