"""Build the v2 passage dataset from local inputs and audit both stages."""

import json
import os
import sys
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.binary import DATA, SPLITS, STRESS
from src.binary.dataset import group, sources, validate
from src.binary.text_preprocess import MAX_WORDS, indicators, preprocess


def _canonical_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split()).casefold()


def counts(rows):
    ai = [r for r in rows if r["label"]]
    return {
        "total": len(rows),
        "docs": len({r["document_id"] for r in rows}),
        "human": len(rows) - len(ai),
        "ai": len(ai),
        "per_tier": Counter(r["intervention_type"] for r in ai),
        "per_llm": Counter(r["model_name"] for r in ai),
        "per_split": Counter(r["split"] for r in rows),
    }


def audit(groups):
    from sklearn.metrics import roc_auc_score

    total = Counter()
    by_split = {}
    by_tier = defaultdict(Counter)
    for name, rows in groups.items():
        flags = Counter()
        for row in rows:
            text = row["text"]
            found = indicators(text)
            for bucket in (total, flags, by_tier[row["intervention_type"]]):
                bucket.update(found)
                bucket["max_words"] = max(bucket["max_words"], len(text.split()))
        by_split[name] = {**counts(rows), "artifacts": flags}
    test = groups["test"]
    auc = roc_auc_score([r["label"] for r in test], [len(r["text"].split()) for r in test])
    return {
        "splits": by_split,
        "artifacts": total,
        "artifacts_by_tier": by_tier,
        "test_length_auroc": float(auc),
    }


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    raw, clean = defaultdict(list), defaultdict(list)
    ledger = []
    for row in sources():
        raw[group(row)].append(row)
    validate(raw)
    stats = {"before": audit(raw)}
    with ProcessPoolExecutor(max_workers=min(os.cpu_count() or 1, 4)) as pool:
        for name, rows in raw.items():
            passages = pool.map(preprocess, (r["text"] for r in rows), chunksize=128)
            for row, p in zip(rows, passages, strict=True):
                words = len(p.text.split())
                if p.events:
                    ledger.append(
                        {
                            "passage_id": row["passage_id"],
                            "split": row["split"],
                            "reason": p.events[-1],
                            "events": p.events,
                            "dropped": not p.text,
                            "words_before": len(row["text"].split()),
                            "words_after": words,
                        }
                    )
                if p.text:
                    clean[name].append(
                        dict(
                            row,
                            text=p.text,
                            text_wseg=p.text_wseg,
                            word_count=words,
                            sentence_count=p.sentence_count,
                        )
                    )
            print(f"{name}: {len(rows)} -> {len(clean[name])}", flush=True)

    human_canon = {
        r["passage_id"]: _canonical_text(r["text"])
        for split in SPLITS
        for r in clean[split]
        if not r["label"]
    }
    kept_stress = []
    dropped_stress = 0
    for row in clean[STRESS]:
        src_text = human_canon.get(row["source_passage_id"])
        if src_text is not None and _canonical_text(row["text"]) == src_text:
            dropped_stress += 1
            ledger.append(
                {
                    "passage_id": row["passage_id"],
                    "split": row["split"],
                    "reason": "p_light_identical_to_human",
                    "events": ("p_light_identical_to_human",),
                    "dropped": True,
                    "words_before": row["word_count"],
                    "words_after": 0,
                }
            )
            continue
        kept_stress.append(row)
    clean[STRESS] = kept_stress
    if dropped_stress:
        print(f"{STRESS} exact human-collision filter: dropped {dropped_stress}", flush=True)

    stats["checks"] = validate(clean)
    stats["after"] = audit(clean)
    stats["events"] = Counter(event for entry in ledger for event in entry["events"])
    flags = stats["after"]["artifacts"]
    if (
        any(
            flags[k]
            for k in (
                "curly_quotes",
                "em_or_en_dash",
                "non_NFC_unicode",
                "has_newline",
                "prompt_domain_leadin",
            )
        )
        or flags["max_words"] > MAX_WORDS
    ):
        raise ValueError(f"Surface checks failed: {flags}")
    stats["checks"]["surface_and_length"] = True
    report = json.dumps(stats, indent=2)
    DATA.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DATA) as tmp:
        for name, rows in {**clean, "cleaning_ledger": ledger}.items():
            write_rows(Path(tmp) / f"{name}.jsonl", rows)
        for path in Path(tmp).iterdir():
            path.replace(DATA / path.name)
    (DATA / "dataset_stats.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
