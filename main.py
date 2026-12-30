import os
from datetime import date
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from google import genai

app = FastAPI(
    title="FitMate AI",
    description="Personal voice and touch fitness assistant",
    version="1.0.0",
)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=5000)


class ChatResponse(BaseModel):
    reply: str


class DailyRecord(BaseModel):
    record_date: date = Field(default_factory=date.today)
    food: Optional[str] = None
    water_ml: int = Field(default=0, ge=0)
    walking_km: float = Field(default=0, ge=0)
    workout: Optional[str] = None
    sleep_hours: float = Field(default=0, ge=0, le=24)
    weight_kg: Optional[float] = Field(default=None, gt=0)


@app.get("/")
def home():
    return {
        "app": "FitMate AI",
        "status": "running",
        "version": "1.0.0",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "gemini_configured": client is not None,
    }


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    if client is None:
        raise HTTPException(
            status_code=503,
            detail="Gemini API key is not configured",
        )

    system_prompt = """
You are FitMate AI, a friendly personal fitness assistant.

Help with healthy weight management, estimated calories and protein,
water tracking, walking, workouts, and practical daily fitness guidance.

Guidelines:
- Give affordable, practical Indian food suggestions.
- Clearly identify nutrition values as estimates.
- Never invent health records.
- Do not claim that anything was saved unless the app confirms it.
- Avoid extreme diets and unsafe weight-loss advice.
- Ask for missing portion details when necessary.
- Be supportive and concise.
"""

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=f"{system_prompt}\n\nUser: {request.message}",
        )
        if not response.text:
            raise HTTPException(
                status_code=502,
                detail="Gemini returned an empty response",
            )
        return ChatResponse(reply=response.text)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=502,
            detail="AI service temporarily unavailable",
        )
