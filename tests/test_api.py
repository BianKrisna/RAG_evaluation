"""Offline tests for the web API: no PDF, no LLM, no LangSmith, no network.

    venv/bin/python -m pytest tests/test_api.py

The routes are tested with a fake service, so they run in about a second.
"""
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api.app import FRONTEND, create_app  # noqa: E402
from api.service import RagService  # noqa: E402
from eval_rag import comparison_tables  # noqa: E402


# ---------- a fake service with the same methods as RagService ----------

class FakeService:
    def __init__(self, fail=False):
        self.fail = fail   # True: act like retrieval found nothing

    def status(self):
        return {"provider": "ollama", "model": "gen", "judge_model": "judge",
                "ollama_ok": True, "problem": None}

    def architectures(self):
        return [{"name": n, "description": "", "settings": {}}
                for n in ("baseline", "hybrid", "reranked")]

    def examples(self):
        return [{"id": "f01", "type": "factual", "question": "What is TCP?"}]

    def ask(self, question, architecture):
        if self.fail:
            raise RuntimeError("no context retrieved")
        return {"architecture": architecture, "answer": f"answer to {question}",
                "chunks": [{"source": "book.pdf", "page": 3, "text": "chunk"}],
                "seconds": 0.1, "error": None}

    def compare(self, question):
        return {"question": question,
                "results": [self.ask(question, a["name"]) for a in self.architectures()]}

    def list_runs(self):
        return [{"id": "2026-01-01_120000"}]

    def run_summary(self, run_id):
        return {"id": run_id} if run_id == "2026-01-01_120000" else None


@pytest.fixture
def client():
    with TestClient(create_app(FakeService())) as c:
        yield c


# ---------- routes ----------

@pytest.mark.parametrize("path", ["/api/status", "/api/architectures", "/api/examples", "/api/results"])
def test_get_routes(client, path):
    assert client.get(path).status_code == 200


def test_ask(client):
    r = client.post("/api/ask", json={"question": "  What is TCP?  ", "architecture": "hybrid"})
    assert r.status_code == 200
    assert r.json()["architecture"] == "hybrid"
    assert r.json()["answer"] == "answer to What is TCP?"   # spaces were stripped


def test_ask_default_architecture_is_reranked(client):
    assert client.post("/api/ask", json={"question": "q"}).json()["architecture"] == "reranked"


@pytest.mark.parametrize("body", [
    {},                                             # no question
    {"question": ""},                               # empty
    {"question": "   "},                            # only spaces
    {"question": "x" * 1001},                       # too long
    {"question": "q", "architecture": "magic"},     # unknown architecture
])
def test_ask_bad_input_is_422(client, body):
    assert client.post("/api/ask", json=body).status_code == 422


def test_ask_retrieval_failure_is_502():
    with TestClient(create_app(FakeService(fail=True))) as c:
        r = c.post("/api/ask", json={"question": "q"})
    assert r.status_code == 502
    assert "no context" in r.json()["detail"]


def test_compare(client):
    r = client.post("/api/compare", json={"question": "q"})
    assert r.status_code == 200
    assert [x["architecture"] for x in r.json()["results"]] == ["baseline", "hybrid", "reranked"]


def test_compare_empty_is_422(client):
    assert client.post("/api/compare", json={"question": " "}).status_code == 422


def test_results(client):
    assert client.get("/api/results/2026-01-01_120000").json() == {"id": "2026-01-01_120000"}
    assert client.get("/api/results/nope").status_code == 404


@pytest.mark.skipif(not FRONTEND.is_dir(), reason="no frontend folder")
def test_frontend_is_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "RAG evaluation demo" in r.text
    assert client.get("/app.js").status_code == 200


# ---------- saved runs: the real RagService code, with a temporary results folder ----------

def question(qtype, scores, error=None):
    """One question of a report; scores is {metric: score or (None, comment)}."""
    metrics = {}
    for metric, s in scores.items():
        score, comment = s if isinstance(s, tuple) else (s, "Score: ok")
        metrics[metric] = {"score": score, "comment": comment}
    return {"type": qtype, "error": error, "metrics": metrics}


REPORT = {
    "date": "2026-01-01T12:00:00", "dataset": "RAG-eval-test", "limit": 2,
    "architectures": {
        "baseline": {
            "settings": {"provider": "ollama", "model": "gen", "judge_model": "judge"},
            "averages": {"correctness": {"mean": 0.5, "n": 2}},
            "questions": [
                question("factual", {"correctness": 1.0}),
                question("keyword", {"correctness": 0.0}),
                question("keyword", {"correctness": (None, "JUDGE_ERROR: timeout")}),
            ],
        },
        "reranked": {
            "settings": {"provider": "ollama", "model": "gen", "judge_model": "judge"},
            "averages": {"correctness": {"mean": 1.0, "n": 1}},
            "questions": [
                question("factual", {"correctness": 1.0}),
                question("keyword", {"correctness": (None, "crashed")}, error="boom"),
            ],
        },
    },
}


@pytest.fixture
def service(tmp_path):
    """A RagService that only knows about saved runs (skips loading the PDF and models)."""
    (tmp_path / "2026-01-01_120000.json").write_text(json.dumps(REPORT), encoding="utf-8")
    (tmp_path / "secret.txt").write_text("not a run", encoding="utf-8")
    svc = RagService.__new__(RagService)
    svc.results_dir = tmp_path
    return svc


def test_list_runs(service):
    [run] = service.list_runs()
    assert run["id"] == "2026-01-01_120000"
    assert run["architectures"] == ["baseline", "reranked"]
    assert run["questions"] == 3
    assert run["model"] == "gen"


@pytest.mark.parametrize("run_id", ["nope", "secret", "../.env", "2026-01-01_120000.json"])
def test_run_summary_only_reads_listed_runs(service, run_id):
    assert service.run_summary(run_id) is None


def test_comparison_tables():
    t = comparison_tables(REPORT)
    assert t["metrics"] == ["correctness"]
    assert t["n_questions"] == 3
    assert t["overall"] == {"baseline": {"correctness": 0.5}, "reranked": {"correctness": 1.0}}
    assert t["problems"] == {"baseline": {"crashed": 0, "judge_failures": 1},
                             "reranked": {"crashed": 1, "judge_failures": 0}}
    # By type: None scores are left out of the mean.
    assert t["by_type"]["correctness"]["types"] == ["factual", "keyword"]
    assert t["by_type"]["correctness"]["rows"]["baseline"] == {"factual": 1.0, "keyword": 0.0}
    assert t["by_type"]["correctness"]["rows"]["reranked"] == {"factual": 1.0}


def test_run_summary_matches_comparison_tables(service):
    assert service.run_summary("2026-01-01_120000") == {"id": "2026-01-01_120000",
                                                       **comparison_tables(REPORT)}


def test_examples_one_per_type():
    from evaluation.examples import EXAMPLE_TYPES
    assert [ex["type"] for ex in RagService.examples()] == list(EXAMPLE_TYPES)
