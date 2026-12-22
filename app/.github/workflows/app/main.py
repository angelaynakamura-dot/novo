import os
from fastapi import FastAPI, HTTPException
from google import genai
from pydantic import BaseModel

app = FastAPI(title="API GenAI com FastAPI")


class PromptRequest(BaseModel):
    prompt: str


def get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="Variável de ambiente GEMINI_API_KEY não configurada.",
        )
    return genai.Client(api_key=api_key)


@app.get("/")
def read_root():
    return {"status": "ok", "message": "API no ar"}


@app.post("/generate")
def generate_text(request: PromptRequest):
    client = get_client()
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=request.prompt,
        )
        return {"response": response.text}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
