"""Replaceable prompt, model and document-generation blocks."""
import os
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

SYSTEM_PROMPT = (
    "You are an assistant for question-answering tasks about one document. "
    "Answer ONLY with information from the retrieved context below. "
    "Do not use your own knowledge, even if you know the answer. "
    "If the context does not contain the answer, reply exactly: "
    "\"I don't know. The document does not cover this.\" "
    "If the context answers only part of the question, answer that part "
    "and say which part the document does not cover. "
    "Keep the answer concise.\n\n"
    "Context:\n"
)


def build_prompt(system_prompt=SYSTEM_PROMPT):
    return ChatPromptTemplate.from_messages([
        ("system", system_prompt + "{context}"), ("human", "{input}"),
    ])


# Generation settings. eval_rag.py reads these for the LangSmith metadata.
GEN_MODEL = "openai/gpt-oss-20b"   # Groq's replacement for the shut-down llama-3.1-8b-instant
OLLAMA_GEN_MODEL = "gpt-oss:20b"   # the same model, run locally by Ollama
TEMPERATURE = 0                    # ChatGroq sends 0 as 1e-8: always pick the most likely token
MAX_TOKENS = 1024                  # includes the model's hidden reasoning tokens
REASONING_EFFORT = "low"           # short reasoning: faster, cheaper, fewer cut-off answers
OLLAMA_NUM_CTX = 8192              # Ollama's context window: prompt + 4 chunks + answer fit easily
PROVIDERS = ("groq", "ollama")


def llm_provider():
    """Who runs the LLMs, from the LLM_PROVIDER env var:
    "groq" (online API, the default) or "ollama" (local, free, no rate limit)."""
    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    if provider not in PROVIDERS:
        raise RuntimeError(f"LLM_PROVIDER must be one of {PROVIDERS}, not {provider!r}")
    return provider


def gen_model_name(provider=None):
    """The generation model for this provider. OLLAMA_GEN_MODEL overrides the local one."""
    if (provider or llm_provider()) == "ollama":
        return os.getenv("OLLAMA_GEN_MODEL", OLLAMA_GEN_MODEL)
    return GEN_MODEL


def check_ollama(models):
    """Fail early, with a clear message, if Ollama is off or a model is not downloaded.
    Without this, every question would crash with a connection error."""
    import httpx
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    if "://" not in host:
        host = "http://" + host
    try:
        tags = httpx.get(f"{host}/api/tags", timeout=5).json()
    except httpx.HTTPError:
        raise RuntimeError(f"Ollama is not running at {host}. Start it: brew services start ollama")
    have = {m["name"] for m in tags.get("models", [])}
    missing = [m for m in models if m not in have and f"{m}:latest" not in have]
    if missing:
        raise RuntimeError("Ollama model(s) not downloaded: " + ", ".join(missing)
                           + ". Run: " + " && ".join(f"ollama pull {m}" for m in missing))


def build_llm(model=None, temperature=TEMPERATURE, max_tokens=MAX_TOKENS,
              reasoning_effort=REASONING_EFFORT):
    provider = llm_provider()
    model = model or gen_model_name(provider)
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=model, temperature=temperature, seed=0,   # seed: same answer every run
            num_predict=max_tokens, num_ctx=OLLAMA_NUM_CTX, reasoning=reasoning_effort,
        )
    from langchain_groq import ChatGroq
    from langchain_core.utils import convert_to_secret_str
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY missing from .env")
    return ChatGroq(
        api_key=convert_to_secret_str(key), model=model, temperature=temperature,
        max_tokens=max_tokens, reasoning_effort=reasoning_effort,
    )


def build_generation(llm=None, prompt=None, **stuff_options):
    """dict(input, context: list[Document]) -> str; accepts parser/format overrides."""
    return create_stuff_documents_chain(
        llm if llm is not None else build_llm(),
        prompt if prompt is not None else build_prompt(), **stuff_options,
    )
