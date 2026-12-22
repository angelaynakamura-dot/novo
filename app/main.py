import os
from fastapi import FastAPI
from pydantic import BaseModel
from google import genai

app = FastAPI(title="API FastAPI + Google GenAI")


class GenerateRequest(BaseModel):
    prompt: str


def get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        return genai.Client(api_key=api_key)
    return genai.Client()


@app.get("/")
def read_root():
    return {"status": "ok"}


@app.post("/generate")
def generate_text(payload: GenerateRequest):
    client = get_client()
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=payload.prompt,
    )
    return {"response": response.text}
