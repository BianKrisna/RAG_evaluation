"""Evaluate one RAG architecture or compare several on a shared LangSmith dataset.

    python eval_rag.py --architectures baseline
    python eval_rag.py --architectures baseline hybrid
    python eval_rag.py --architectures baseline hybrid reranked

Requires LANGSMITH_API_KEY, plus GROQ_API_KEY unless the LLMs run locally:
    LLM_PROVIDER=ollama python eval_rag.py --limit 8    # needs Ollama running
JUDGE_MODEL, OLLAMA_GEN_MODEL and OLLAMA_JUDGE_MODEL are optional.
Every run also saves its scores and answers to results/<date>_<time>.json,
and a short table comparing the architectures to results/<date>_<time>_comparison.md.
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
    summary = save_comparison(report, path)
    print(f"\nSaved results to {path}")
    print(f"Saved comparison to {summary}")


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


def save_comparison(report, json_path):
    """Write the short comparison next to the JSON: <same name>_comparison.md."""
    from pathlib import Path
    path = Path(json_path).with_name(Path(json_path).stem + "_comparison.md")
    path.write_text(comparison_markdown(report), encoding="utf-8")
    return path


def comparison_tables(report):
    """The comparison of the architectures as plain data (no formatting).

    Used by comparison_markdown() and by the web API, so both always show the same numbers.
    Returns a dict:
        date, dataset, limit, n_questions, settings (of the first architecture),
        metrics:  metric names, sorted
        overall:  {architecture: {metric: mean or None}}
        problems: {architecture: {"crashed": n, "judge_failures": n}}
        by_type:  {metric: {"types": [...], "rows": {architecture: {type: mean}}}}
    """
    from evaluation.examples import EXAMPLE_TYPES
    archs = report["architectures"]
    metrics = sorted({key for a in archs.values() for key in a["averages"]})
    overall = {name: {m: a["averages"].get(m, {}).get("mean") for m in metrics}
               for name, a in archs.items()}
    problems = {}
    for name, a in archs.items():
        crashed = sum(1 for q in a["questions"] if q["error"])
        judge_failed = sum(1 for q in a["questions"] for m in q["metrics"].values()
                           if m["score"] is None and (m["comment"] or "").startswith("JUDGE"))
        problems[name] = {"crashed": crashed, "judge_failures": judge_failed}
    by_type = {}
    for metric in metrics:
        rows = {}
        for name, a in archs.items():
            scores = {}
            for q in a["questions"]:
                score = q["metrics"].get(metric, {}).get("score")
                if score is not None:
                    scores.setdefault(q["type"], []).append(score)
            rows[name] = {t: sum(v) / len(v) for t, v in scores.items()}
        types = [t for t in EXAMPLE_TYPES if any(t in row for row in rows.values())]
        by_type[metric] = {"types": types, "rows": rows}
    return {
        "date": report["date"], "dataset": report["dataset"], "limit": report.get("limit"),
        "n_questions": max((len(a["questions"]) for a in archs.values()), default=0),
        "settings": next(iter(archs.values()), {}).get("settings", {}),
        "metrics": metrics, "overall": overall, "problems": problems, "by_type": by_type,
    }


def comparison_markdown(report):
    """Only the comparison of the architectures, as Markdown tables:
    the overall averages, then each metric split by question type."""
    t = comparison_tables(report)
    first = t["settings"]
    limit = f" (`--limit {t['limit']}`)" if t["limit"] else ""

    lines = [
        f"# RAG comparison, {t['date'].replace('T', ' ')}", "",
        f"- Dataset: `{t['dataset']}`, {t['n_questions']} questions per architecture{limit}",
        f"- LLMs on {first.get('provider')}: answers `{first.get('model')}`, "
        f"judge `{first.get('judge_model')}`, prompt `{first.get('system_prompt', 'old')}`",
        "- Scores are means from 0 to 1. The best in each column is **bold**.", "",
        "## Overall", "",
    ]
    problems = {name: [p["crashed"], p["judge_failures"]] for name, p in t["problems"].items()}
    lines += _markdown_table(t["overall"], t["metrics"],
                             extra_header=["crashed", "judge failures"], extra=problems)
    if any(sum(p) for p in problems.values()):
        lines += ["", "**Warning:** some runs crashed or were not judged. "
                      "Do not compare these averages."]

    lines += ["", "## By question type", "",
              "Each cell is the mean over that type's questions only (few questions, so "
              "small differences are noise). `-` means the metric does not apply.", ""]
    for metric in t["metrics"]:
        table = t["by_type"][metric]
        lines += [f"### {metric}", ""] + _markdown_table(table["rows"], table["types"]) + [""]
    return "\n".join(lines).rstrip() + "\n"


def _markdown_table(rows, columns, extra_header=(), extra=None):
    """rows: {architecture: {column: number or None}} -> Markdown table lines.
    The best value of each column is bold (all of them if there is a tie)."""
    best = {c: max((round(r[c], 3) for r in rows.values() if r.get(c) is not None), default=None)
            for c in columns}
    header = ["architecture", *columns, *extra_header]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for name, row in rows.items():
        cells = []
        for c in columns:
            value = row.get(c)
            if value is None:
                cells.append("-")
            elif round(value, 3) == best[c] and len(rows) > 1:
                cells.append(f"**{value:.3f}**")
            else:
                cells.append(f"{value:.3f}")
        cells += [str(x) for x in (extra or {}).get(name, [])]
        lines.append("| " + " | ".join([name, *cells]) + " |")
    return lines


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
