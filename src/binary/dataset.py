"""Split-aware data loading and checks shared by the builder and experiments."""

import gzip
import json
from itertools import combinations

from . import DATA, MAIN_AI, OOD, ROOT, SPLITS, STRESS


def read_jsonl(path):
    with path.open("rb") as file:
        compressed = file.read(2) == b"\x1f\x8b"
    with (gzip.open if compressed else open)(path, "rt", encoding="utf-8-sig") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def _resolve(*stems):
    for stem in stems:
        for suffix in (".jsonl", ".jsonl.gz"):
            path = stem.with_name(stem.name + suffix)
            if path.is_file():
                return path
    raise FileNotFoundError(f"No JSONL source for {stems}")


def sources(root=ROOT):
    bundle = root / "release_bundles/kaggle_dataset_gips_dora"
    data = root / "data"
    cf = data / "counterfactual_stage2_v2"
    for split in (*SPLITS, OOD):
        human = (
            _resolve(data / "ood_non_cs/non_cs_chunks")
            if split == OOD
            else _resolve(bundle / "human" / split, data / "splits_stage2_ready" / split)
        )
        for row in read_jsonl(human):
            if split != OOD and row.get("split", split) != split:
                raise ValueError(f"Wrong split in {human}")
            pid = row.get("passage_id") or row["chunk_id"]
            yield {
                "passage_id": pid,
                "source_passage_id": pid,
                "document_id": row["document_id"],
                "label": 0,
                "intervention_type": "human",
                "model_name": None,
                "split": split,
                "text": row["text"],
            }
        if split == OOD:
            continue
        path = _resolve(
            bundle / "counterfactual" / split, cf / split, cf / "counterfactual_records_dedup"
        )
        for row in read_jsonl(path):
            if row.get("split") != split:
                if path.name.startswith("counterfactual_records_dedup") and row["split"] in SPLITS:
                    continue
                raise ValueError(f"Wrong split in {path}")
            yield {
                "passage_id": row["record_id"],
                "source_passage_id": row["source_passage_id"],
                "document_id": row["source_document_id"],
                "split": split,
                "label": 1,
                "intervention_type": row["intervention_type"],
                "model_name": row["model_name"],
                "text": row["text"],
            }


def group(row):
    return STRESS if row["intervention_type"] == "p_light" else row["split"]


def validate(groups):
    docs = {s: set() for s in (*SPLITS, OOD)}
    models = {s: set() for s in SPLITS}
    ids = set()
    for name in (*SPLITS, OOD, STRESS):
        if not groups[name]:
            raise ValueError(f"Empty split {name}")
        for row in groups[name]:
            split, pid = row["split"], row["passage_id"]
            if group(row) != name or split not in docs:
                raise ValueError(f"Misplaced record {pid} in {name}")
            if not pid or pid in ids or not row["document_id"]:
                raise ValueError(f"Duplicate or missing identifier for {pid}")
            ids.add(pid)
            docs[split].add(row["document_id"])
            if row["label"]:
                if (
                    split == OOD
                    or not row["model_name"]
                    or row["intervention_type"] not in (*MAIN_AI, "p_light")
                ):
                    raise ValueError(f"Invalid AI record {pid}")
                if name != STRESS:
                    models[split].add(row["model_name"])
            elif row["intervention_type"] != "human":
                raise ValueError(f"Invalid Human record {pid}")
    for left, right in combinations(docs, 2):
        if docs[left] & docs[right]:
            raise ValueError(f"Document overlap {left}/{right}")
    if (models["train"] | models["dev"]) & models["test"]:
        raise ValueError("Generator overlap with Test")
    if models["train"] != models["dev"] or len(models["train"]) != 5 or len(models["test"]) != 9:
        raise ValueError("Expected 5 shared seen and 9 unseen generators")
    if any(r["model_name"] not in models[r["split"]] for r in groups[STRESS]):
        raise ValueError("Unexpected stress-test generator")
    return {
        "disjoint_documents": True,
        "disjoint_generators": True,
        "no_p_light_in_main": True,
        "seen": sorted(models["train"]),
        "unseen": sorted(models["test"]),
    }


def load_groups(data=DATA):
    groups = {name: list(read_jsonl(data / f"{name}.jsonl")) for name in (*SPLITS, OOD, STRESS)}
    validate(groups)
    groups[STRESS] = [r for r in groups[STRESS] if r["split"] == "test"]
    return groups
