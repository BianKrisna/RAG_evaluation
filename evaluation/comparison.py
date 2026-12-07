"""Sequential experiments over one materialized dataset snapshot."""
from uuid import uuid4
from datetime import datetime, timezone
from langsmith import Client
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
    results = {}
    for name, chain in chains.items():
        results[name] = evaluate_rag(
            chain, dataset_name, experiment_prefix=f"{name}-{comparison_id}",
            client=client, max_concurrency=1, data=examples,
            metadata={"architecture": name, "comparison_id": comparison_id,
                      "dataset_name": dataset_name,
                      "dataset_snapshot": snapshot_time.isoformat(),
                      "num_examples": len(examples),
                      "settings": (settings or {}).get(name, {})},
        )
    return results
