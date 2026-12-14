"""Live check: do our Groq models accept temperature=0, and is the output repeatable?

    venv/bin/python tests/check_temperature.py

Checks the generation model (rag/generation.py) and the judge (evaluation/evaluators.py).
Uses GROQ_API_KEY from .env. Makes about 12 small API calls. Changes nothing.
For the local models: LLM_PROVIDER=ollama venv/bin/python tests/check_temperature.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv

load_dotenv(ROOT / ".env")
os.environ["LANGSMITH_TRACING"] = "false"   # keep test calls out of LangSmith

MESSAGES = [{"role": "user", "content": "In two sentences, what does a router do in a computer network?"}]
REPEATS = 3


def short(error):
    return " ".join(str(error).split())[:200]


def repeat(call):
    """Run call() REPEATS times and say if the answers were identical."""
    try:
        outputs = [call() for _ in range(REPEATS)]
    except Exception as error:
        print(f"    FAILED -> {short(error)}")
        return
    if any(not text.strip() for text in outputs):
        print("    WARNING: an answer was empty (maybe max_tokens used up by reasoning)")
    same = len(set(outputs)) == 1
    print(f"    {'SAME every run' if same else f'DIFFERENT ({len(set(outputs))} versions in {REPEATS} runs)'}")
    print(f"    answer: {short(outputs[0])}")


def check(title, llm):
    name = getattr(llm, "model_name", None) or llm.model   # ChatGroq / ChatOllama
    print(f"\n=== {title}: {name} ({type(llm).__name__})")
    print(f"  temperature: {llm.temperature!r}")
    if type(llm).__name__ != "ChatGroq":
        print("  [through LangChain, the way the project calls it]")
        repeat(lambda: llm.invoke(MESSAGES).content)
        return
    print("  [raw Groq API, temperature=0 exactly]")
    from groq import Groq
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    extra = {"reasoning_effort": llm.reasoning_effort} if llm.reasoning_effort else {}
    repeat(lambda: client.chat.completions.create(
        model=llm.model_name, messages=MESSAGES, temperature=0,
        max_tokens=llm.max_tokens, **extra).choices[0].message.content or "")
    print("  [through LangChain, the way the project calls it]")
    repeat(lambda: llm.invoke(MESSAGES).content)


if __name__ == "__main__":
    from rag.generation import build_llm
    from evaluation.evaluators import _judge
    check("Generation model", build_llm())
    check("Judge model", _judge())
