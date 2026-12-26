"""STEP 7 - The web app: one API endpoint and one page."""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.generate import MIN_SIMILARITY, NOT_FOUND, write_answer
from app.search import SearchEngine

PAGE = Path(__file__).parent / "static" / "index.html"
CACHE_SIZE = 500


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model and index once at startup, not on every request.
    app.state.engine = SearchEngine()
    app.state.cache = {}
    yield


app = FastAPI(title="DocsPilot", lifespan=lifespan)


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=300)


class Source(BaseModel):
    number: int
    title: str
    heading: str
    text: str
    url: str


class Answer(BaseModel):
    answer: str | None  # None means "search results only"
    sources: list[Source]


def page_url(page: str) -> str:
    path = page.removesuffix(".md").removesuffix("index").strip("/")
    return f"https://fastapi.tiangolo.com/{path}/"


# Plain `def`, not `async def`: the search is CPU work and would block an async server.
# FastAPI runs plain functions in separate threads.
@app.post("/ask")
def ask(body: Question, request: Request) -> Answer:
    question = " ".join(body.question.split())
    cache = request.app.state.cache
    if question.lower() in cache:  # the same question twice costs nothing
        return cache[question.lower()]

    chunks, similarity = request.app.state.engine.search(question)
    if similarity < MIN_SIMILARITY:
        return Answer(answer=NOT_FOUND, sources=[])

    answer = write_answer(question, chunks)
    if answer == NOT_FOUND:  # the second safety net: the LLM read the chunks and said no
        return Answer(answer=NOT_FOUND, sources=[])

    result = Answer(
        answer=answer,
        sources=[Source(number=n, title=c.title, heading=c.heading, text=c.text,
                        url=page_url(c.page)) for n, c in enumerate(chunks, start=1)],
    )
    if result.answer and len(cache) < CACHE_SIZE:
        cache[question.lower()] = result
    return result


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(PAGE)
