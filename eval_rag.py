"""Evaluate one RAG architecture or compare several on a shared LangSmith dataset.

    python eval_rag.py --architectures baseline
    python eval_rag.py --architectures baseline hybrid
    python eval_rag.py --architectures baseline hybrid reranked

Requires LANGSMITH_API_KEY, plus GROQ_API_KEY unless the LLMs run locally:
    LLM_PROVIDER=ollama python eval_rag.py --limit 8    # needs Ollama running
JUDGE_MODEL, OLLAMA_GEN_MODEL and OLLAMA_JUDGE_MODEL are optional.
Every run also saves its scores and answers to results/<date>_<time>.json.
"""
import argparse
import hashlib
from datetime import datetime


def configure_environment():
    import os
    from dotenv import load_dotenv

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    load_dotenv()
    os.environ.setdefault("LANGSMITH_TRACING", "true")
    os.environ.setdefault("LANGSMITH_PROJECT", "RAG_langchain")


def main(argv=None):
    configure_environment()
    from langsmith import Client
    from rag import ARCHITECTURES, prepare_resources
    from rag.architectures import ARCHITECTURE_SETTINGS
    from rag.generation import (
        MAX_TOKENS, REASONING_EFFORT, SYSTEM_PROMPT, TEMPERATURE, check_ollama, gen_model_name,
        llm_provider,
    )
    from evaluation import create_or_get_dataset
    from evaluation.evaluators import judge_model_name
    from evaluation.examples import EVAL_EXAMPLES, DATASET_NAME
    from evaluation.comparison import compare_architectures

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architectures", nargs="+", choices=ARCHITECTURES, default=["baseline", "hybrid"])
    parser.add_argument("--dataset", default=DATASET_NAME,
                        help="base dataset name; a fingerprint of the examples is appended")
    parser.add_argument("--limit", type=int, metavar="N",
                        help="only the first N questions of each type (fewer LLM calls)")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be 1 or more")
    example_ids = first_per_type(EVAL_EXAMPLES, args.limit) if args.limit else None
    if example_ids:
        print(f"[eval] --limit {args.limit}: {len(example_ids)} questions per architecture")
    provider, gen_model, judge_model = llm_provider(), gen_model_name(), judge_model_name()
    if provider == "ollama":
        check_ollama([gen_model, judge_model])   # stop now, not after 100 crashed questions
    print(f"[eval] LLMs on {provider}: answers {gen_model}, judge {judge_model}")
    client = Client()
    dataset_name = create_or_get_dataset(args.dataset, EVAL_EXAMPLES, client=client)
    resources = prepare_resources()
    chains = {name: ARCHITECTURES[name](resources) for name in args.architectures}
    common = {"chunk_size": 1024, "chunk_overlap": 100,
              "embedding_model": "all-MiniLM-L6-v2", "normalize_embeddings": True,
              "provider": provider, "model": gen_model, "judge_model": judge_model,
              "temperature": TEMPERATURE,
              # short hash: shows which prompt a run used, so old and new results are not mixed
              "system_prompt": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:8],
              "max_tokens": MAX_TOKENS, "reasoning_effort": REASONING_EFFORT}
    settings = {name: {**common, **ARCHITECTURE_SETTINGS.get(name, {})} for name in chains}
    results = compare_architectures(chains, dataset_name, settings=settings, client=client,
                                    example_ids=example_ids)
    report = {"date": datetime.now().isoformat(timespec="seconds"), "dataset": dataset_name,
              "limit": args.limit, "architectures": {}}
    for name, result in results.items():
        experiment = client.read_project(project_name=result.experiment_name)
        print(f"{name}: {experiment.url}")
        print_failures(name, result)
        report["architectures"][name] = {
            "experiment": result.experiment_name, "url": experiment.url,
            "settings": settings[name], **experiment_report(result),
        }
    path = save_report(report)
    print(f"\nSaved results to {path}")


def experiment_report(result):
    """One experiment as plain data: the average of each metric, then every question.

    Averages leave out scores of None (crash, judge failure, NOT_APPLICABLE),
    the same way LangSmith does, so the numbers match the LangSmith page.
    """
    from collections import defaultdict
    scores, questions = defaultdict(list), []
    for row in result:
        run, example = row["run"], row["example"]
        outputs = run.outputs or {}
        metrics = {}
        for res in row["evaluation_results"]["results"]:
            metrics[res.key] = {"score": res.score, "comment": res.comment}
            if res.score is not None:
                scores[res.key].append(res.score)
        questions.append({
            "id": (example.metadata or {}).get("example_id"),
            "type": (example.metadata or {}).get("type"),
            "question": example.inputs.get("question"),
            "reference": (example.outputs or {}).get("answer"),
            "answer": outputs.get("answer"),
            "pages": outputs.get("pages", []),
            "error": run.error,
            "metrics": metrics,
        })
    averages = {key: {"mean": round(sum(v) / len(v), 4), "n": len(v)}
                for key, v in sorted(scores.items())}
    return {"averages": averages, "questions": questions}


def save_report(report, folder="results"):
    """Write the report to results/<date>_<time>.json and return the path.
    A new run never overwrites an old file."""
    import json
    from pathlib import Path
    path = Path(folder) / f"{datetime.now():%Y-%m-%d_%H%M%S}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def first_per_type(examples, n):
    """Ids of the first n examples of each type, in benchmark.json order.

    Always the same questions for the same n, so limited runs stay comparable.
    """
    from collections import Counter
    taken, ids = Counter(), set()
    for ex in examples:
        if taken[ex["type"]] < n:
            taken[ex["type"]] += 1
            ids.add(ex["id"])
    return ids


def print_failures(name, result):
    """Report crashed runs and judge failures separately."""
    from collections import Counter
    from evaluation.evaluators import NOT_APPLICABLE
    failed, total = Counter(), Counter()
    runs = crashed = 0
    for row in result:
        runs += 1
        if row["run"].error:
            crashed += 1
            continue
        for res in row["evaluation_results"]["results"]:
            if (res.comment or "").startswith(NOT_APPLICABLE):
                continue   # e.g. recall or relevance on an unanswerable question: nothing to measure
            total[res.key] += 1
            if res.score is None:
                failed[res.key] += 1
    print(f"  RAG chain: {crashed}/{runs} runs crashed")
    for key in sorted(total):
        flag = "  <-- check the judge" if failed[key] > 0.1 * total[key] else ""
        print(f"  {key}: {failed[key]}/{total[key]} judge failures{flag}")
    if crashed or any(failed.values()):
        print(f"  INCOMPLETE: do not compare {name}'s averages with other architectures")


if __name__ == "__main__":
    main()
