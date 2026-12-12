"""FastAPI routes for the RAG demo.

    venv/bin/uvicorn api.app:app --port 8000
    then open http://localhost:8000/docs for the interactive API docs.
"""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    architecture: str = "reranked"


class CompareRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


def create_app(service=None) -> FastAPI:

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.service is None:
            from api.service import RagService
            app.state.service = RagService()
        yield

    app = FastAPI(title="RAG evaluation demo", lifespan=lifespan,
                  description="Ask a networking textbook questions with 3 retrieval "
                              "architectures, and browse the saved evaluation results.")
    app.state.service = service

    def svc():
        return app.state.service

    def clean_question(text: str) -> str:
        text = text.strip()
        if not text:
            raise HTTPException(422, "question must not be empty")
        return text

    def check_architecture(name: str):
        known = [a["name"] for a in svc().architectures()]
        if name not in known:
            raise HTTPException(422, f"unknown architecture {name!r}; choose one of {known}")

    # Plain `def` (not async): FastAPI runs these in a thread, so a slow LLM call
    # does not block the server.

    @app.get("/api/status")
    def status():
        return svc().status()

    @app.get("/api/architectures")
    def architectures():
        return svc().architectures()

    @app.get("/api/examples")
    def examples():
        return svc().examples()

    @app.post("/api/ask")
    def ask(body: AskRequest):
        question = clean_question(body.question)
        check_architecture(body.architecture)
        try:
            return svc().ask(question, body.architecture)
        except RuntimeError as exc:   # retrieval failed: nothing to show
            raise HTTPException(502, str(exc))

    @app.post("/api/compare")
    def compare(body: CompareRequest):
        try:
            return svc().compare(clean_question(body.question))
        except RuntimeError as exc:
            raise HTTPException(502, str(exc))

    @app.get("/api/results")
    def results():
        return svc().list_runs()

    @app.get("/api/results/{run_id}")
    def result(run_id: str):
        summary = svc().run_summary(run_id)
        if summary is None:
            raise HTTPException(404, f"no results run {run_id!r}")
        return summary

    # The frontend (step 2) is served from the same server. Mounted last, so /api/* wins.
    if FRONTEND.is_dir():
        app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
    else:
        @app.get("/", include_in_schema=False)
        def home():
            return JSONResponse({"message": "API is running; the frontend is not built yet.",
                                 "docs": "/docs"})

    return app


app = create_app()
