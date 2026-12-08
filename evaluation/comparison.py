"""Sequential experiments over one materialized dataset snapshot.

Two phases, so a local Ollama setup loads each model only once:
    1. answer: every architecture answers every question (only the generator is used)
    2. judge:  the judges score every answer (only the judge model is used)
Answers and scores end up in the same LangSmith experiment, as before.
"""
from uuid import uuid4
from datetime import datetime, timezone
from time import monotonic, sleep
from langsmith import Client, evaluate_existing
from .evaluators import ALL_EVALUATORS
from .runner import evaluate_rag


def compare_architectures(chains, dataset_name, settings=None, client=None, example_ids=None):
    """example_ids: optional set of benchmark ids (e.g. {"f01", "k01"}) to run on;
    None runs every example in the dataset."""
    client = client or Client()
    snapshot_time = datetime.now(timezone.utc)
    examples = list(client.list_examples(dataset_name=dataset_name, as_of=snapshot_time))
    if example_ids is not None:
        examples = [ex for ex in examples if (ex.metadata or {}).get("example_id") in example_ids]
    if not examples:
        raise ValueError("Comparison dataset is empty")
    comparison_id = str(uuid4())

    # Phase 1: answers only (evaluators=[] means no judge calls yet).
    answered = {}
    for name, chain in chains.items():
        print(f"[eval] answering with {name} ...")
        answered[name] = evaluate_rag(
            chain, dataset_name, experiment_prefix=f"{name}-{comparison_id}",
            client=client, max_concurrency=1, data=examples, evaluators=[],
            metadata={"architecture": name, "comparison_id": comparison_id,
                      "dataset_name": dataset_name,
                      "dataset_snapshot": snapshot_time.isoformat(),
                      "num_examples": len(examples),
                      "settings": (settings or {}).get(name, {})},
        )

    # The answers are uploaded in the background; make sure LangSmith has all of them.
    client.flush()
    for result in answered.values():
        _wait_for_runs(client, result.experiment_name, len(examples))

    # Phase 2: load the answers back and add the judge scores to the same experiments.
    results = {}
    for name, result in answered.items():
        print(f"[eval] judging {name} ...")
        results[name] = evaluate_existing(
            result.experiment_name, evaluators=ALL_EVALUATORS, client=client, max_concurrency=1,
        )
    return results


def _wait_for_runs(client, experiment_name, expected, timeout=120, every=3):
    """Wait until LangSmith lists all `expected` answers of the experiment.
    New runs take a few seconds to show up; judging too early would skip some."""
    deadline = monotonic() + timeout
    while True:
        found = sum(1 for _ in client.list_runs(project_name=experiment_name, is_root=True))
        if found >= expected:
            return
        if monotonic() > deadline:
            raise RuntimeError(f"LangSmith shows only {found}/{expected} answers for "
                               f"{experiment_name} after {timeout}s; try again later.")
        sleep(every)
