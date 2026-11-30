"""Replaceable prompt, model and document-generation blocks."""
import os
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

SYSTEM_PROMPT = (
    "You are an assistant for question-answering tasks. "
    "Use the following pieces of retrieved context to answer the question. "
    "If you don't know the answer, say that you don't know. "
    "Keep the answer concise.\n\n"
)


def build_prompt(system_prompt=SYSTEM_PROMPT):
    return ChatPromptTemplate.from_messages([
        ("system", system_prompt + "{context}"), ("human", "{input}"),
    ])


# Generation settings. eval_rag.py reads these for the LangSmith metadata.
GEN_MODEL = "openai/gpt-oss-20b"   # Groq's replacement for the shut-down llama-3.1-8b-instant
TEMPERATURE = 0                    # ChatGroq sends 0 as 1e-8: always pick the most likely token
MAX_TOKENS = 1024                  # includes the model's hidden reasoning tokens
REASONING_EFFORT = "low"           # short reasoning: faster, cheaper, fewer cut-off answers


def build_llm(model=GEN_MODEL, temperature=TEMPERATURE, max_tokens=MAX_TOKENS,
              reasoning_effort=REASONING_EFFORT):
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
