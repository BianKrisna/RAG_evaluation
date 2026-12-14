"""The RAG side of the web API: builds the chains once and answers questions.

No web code here, so this can be used and tested without a server.
"""
import json
import os
import random
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
DESCRIPTIONS = {
    "baseline": "Dense vector search (FAISS)",
    "hybrid": "Dense + BM25 keyword search, fused with RRF",
    "reranked": "Hybrid, then a cross-encoder picks the best 4 chunks",
}


class RagService:
    """Loads the PDF, builds the index and the 3 chains once, then answers questions."""

    def __init__(self, results_dir=RESULTS_DIR):
        os.environ.setdefault("LANGSMITH_PROJECT", "RAG_langchain-demo")  # keep demo traces apart
        from eval_rag import configure_environment
        configure_environment()                       # loads .env (LLM_PROVIDER, keys, ...)
        from rag import ARCHITECTURES, prepare_resources
        print("[api] loading the PDF and building the index ...")
        resources = prepare_resources()
        self.chains = {name: make(resources) for name, make in ARCHITECTURES.items()}
        self.results_dir = Path(results_dir)
        self._lock = threading.Lock()   # one question at a time: the local LLM runs one model
        print(f"[api] ready: {', '.join(self.chains)}")

    # --- questions -----------------------------------------------------------

    def ask(self, question: str, architecture: str) -> dict:
        """Answer one question with one architecture.

        The chain is streamed: the retrieved chunks arrive before the answer, so if the
        LLM fails (e.g. Ollama is off) we can still show the chunks plus the error.
        """
        start = time.perf_counter()
        context, answer, error = [], "", None
        with self._lock:
            try:
                for part in self.chains[architecture].stream({"input": question}):
                    context = part.get("context", context)
                    answer += part.get("answer", "")
            except Exception as exc:
                first_line = (str(exc).splitlines() or [""])[0]
                error = f"{type(exc).__name__}: {first_line[:200]}"
        if error and not context:
            raise RuntimeError(error)   # retrieval itself failed: nothing to show
        chunks = [{"source": Path(str(doc.metadata.get("source", ""))).name,
                   "page": doc.metadata.get("page"),
                   "text": doc.page_content}
                  for doc in context]
        return {"architecture": architecture, "answer": answer, "chunks": chunks,
                "seconds": round(time.perf_counter() - start, 2), "error": error}

    def compare(self, question: str) -> dict:
        """The same question to every architecture, one after the other."""
        return {"question": question,
                "results": [self.ask(question, name) for name in self.chains]}

    # --- information for the page ----------------------------------------------

    def architectures(self) -> list:
        from rag.architectures import ARCHITECTURE_SETTINGS
        return [{"name": name, "description": DESCRIPTIONS.get(name, ""),
                 "settings": ARCHITECTURE_SETTINGS.get(name, {})}
                for name in self.chains]

    def status(self) -> dict:
        """Which LLMs answer, and whether Ollama is reachable (never raises)."""
        from rag.generation import check_ollama, gen_model_name, llm_provider
        from evaluation.evaluators import judge_model_name
        provider, model, judge = llm_provider(), gen_model_name(), judge_model_name()
        ollama_ok, problem = None, None
        if provider == "ollama":
            try:
                check_ollama([model])
                ollama_ok = True
            except RuntimeError as exc:
                ollama_ok, problem = False, str(exc)
        return {"provider": provider, "model": model, "judge_model": judge,
                "ollama_ok": ollama_ok, "problem": problem}

    @staticmethod
    def examples() -> list:
        """One random benchmark question per type, as starter buttons."""
        from evaluation.examples import EVAL_EXAMPLES, EXAMPLE_TYPES
        return [{"id": ex["id"], "type": ex["type"], "question": ex["question"]}
                for t in EXAMPLE_TYPES
                for ex in [random.choice([e for e in EVAL_EXAMPLES if e["type"] == t])]]

    # --- saved evaluation runs (results/*.json) ---------------------------------

    def _run_files(self) -> dict:
        """{run_id: path}; run_id is the file name without .json, newest first."""
        files = sorted(self.results_dir.glob("*.json"), reverse=True)
        return {path.stem: path for path in files}

    def list_runs(self) -> list:
        runs = []
        for run_id, path in self._run_files().items():
            report = json.loads(path.read_text(encoding="utf-8"))
            archs = report.get("architectures", {})
            first = next(iter(archs.values()), {}).get("settings", {})
            runs.append({
                "id": run_id, "date": report.get("date"), "dataset": report.get("dataset"),
                "limit": report.get("limit"), "architectures": list(archs),
                "questions": max((len(a.get("questions", [])) for a in archs.values()), default=0),
                "provider": first.get("provider"), "model": first.get("model"),
                "judge_model": first.get("judge_model"),
            })
        return runs

    def run_summary(self, run_id: str):
        """The comparison tables of one run, or None if there is no such run.
        Only names from the results folder are accepted, so no other file can be read."""
        from eval_rag import comparison_tables
        path = self._run_files().get(run_id)
        if path is None:
            return None
        report = json.loads(path.read_text(encoding="utf-8"))
        return {"id": run_id, **comparison_tables(report)}
