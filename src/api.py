import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag import answer

logger = logging.getLogger("uvicorn.error")
app = FastAPI(title="Kerala Land Copilot API")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class Source(BaseModel):
    title: str
    page: int
    section: str | None = None
    effective_date: str = "unknown"
    source_url: str = "unknown"
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> dict:
    try:
        return answer(req.question.strip())
    except Exception as exc:
        logger.exception("Error while answering")
        raise HTTPException(status_code=500, detail="Something went wrong while answering.") from exc