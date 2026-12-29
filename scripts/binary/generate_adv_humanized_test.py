"""Generate 1,500 CS Adversarial Humanized AI test passages via OpenRouter (0% Train/Dev leakage)."""

import argparse
import hashlib
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.binary import DATA, SPLITS
from src.binary.dataset import read_jsonl
from src.binary.text_preprocess import indicators, preprocess

OUT_PATH = DATA / "adv_humanized_test.jsonl"
STATS_PATH = DATA / "adv_humanized_stats.json"
PARTIAL_PATH = DATA / "adv_humanized_test.partial.jsonl"

PRIMARY_MODELS = (
    ("google/gemma-4-31b-it", "google/gemini-2.5-flash-lite"),
    ("mistralai/mistral-small-3.2-24b-instruct", "mistralai/mistral-small-24b-instruct-2501"),
    ("minimax/minimax-m3.1-flash", "google/gemini-2.5-flash-lite"),
)
FORBIDDEN_MARKERS = (
    "tuy nhiên",
    "bên cạnh đó",
    "ngoài ra",
    "nhìn chung",
    "tóm lại",
    "đáng chú ý",
    "hơn nữa",
    "trong bối cảnh",
    "đồng thời",
    "nhằm",
    "đảm bảo",
    "tối ưu hóa",
)
SYSTEM_PROMPT = (
    "Bạn là một sinh viên đại học ngành Khoa học máy tính tại Việt Nam đang biên tập lại "
    "một đoạn văn trong luận văn tốt nghiệp của chính mình cho tự nhiên hơn. "
    "Chỉ trả về đúng MỘT đoạn văn tiếng Việt thuần (không tiêu đề, không gạch đầu dòng, "
    "không markdown, không trích dẫn [1], không lời mở đầu hay giải thích)."
)


def make_user_prompt(human_text: str, target_words: int) -> str:
    lo = max(55, int(target_words * 0.85))
    hi = min(195, int(target_words * 1.15))
    return (
        f"Hãy viết lại đoạn văn học thuật CNTT dưới đây giữ nguyên toàn bộ ý chính, "
        f"thuật ngữ chuyên ngành và số liệu (khoảng {lo}–{hi} từ, ít nhất 2 câu hoàn chỉnh).\n"
        f"Yêu cầu bắt buộc để văn phong tự nhiên như sinh viên Việt Nam tự viết:\n"
        f"1. Tuyệt đối KHÔNG dùng các cụm từ nối kiểu máy dịch/AI sau: "
        f"\"tuy nhiên\", \"bên cạnh đó\", \"ngoài ra\", \"nhìn chung\", \"tóm lại\", "
        f"\"đáng chú ý\", \"hơn nữa\", \"trong bối cảnh\", \"đồng thời\", \"nhằm\", \"đảm bảo\", \"tối ưu hóa\".\n"
        f"2. Xen kẽ câu ngắn và câu dài tự nhiên, tránh cấu trúc đối xứng đều đặn.\n"
        f"3. Thay đổi cách diễn đạt và trật tự mệnh đề rõ rệt so với bản gốc (không sao chép nguyên câu).\n\n"
        f"Đoạn gốc:\n{human_text}"
    )


def word_jaccard(a: str, b: str) -> float:
    sa, sb = set(a.lower().split()), set(b.lower().split())
    return len(sa & sb) / max(len(sa | sb), 1)


def select_sources(test_rows, n_sources: int = 500, seed: int = 42):
    """Stratified deterministic pick across all 37 Test theses (prefer >=65 words)."""
    rng = random.Random(seed)
    by_doc = defaultdict(list)
    for r in test_rows:
        if r["label"] == 0 and r["word_count"] >= 65:
            by_doc[r["document_id"]].append(r)
    for doc_id in sorted(by_doc):
        rng.shuffle(by_doc[doc_id])
    selected = []
    docs = sorted(by_doc)
    cursor = {d: 0 for d in docs}
    while len(selected) < n_sources:
        added = False
        for d in docs:
            if cursor[d] < len(by_doc[d]):
                selected.append(by_doc[d][cursor[d]])
                cursor[d] += 1
                added = True
                if len(selected) == n_sources:
                    break
        if not added:
            break
    return selected


def call_openrouter(api_key: str, model: str, user_prompt: str, timeout: int = 60):
    payload = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.85,
            "max_tokens": 512,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/huyzzz/gips-dora",
            "X-Title": "CS-Adv-Humanized-Test",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = data["choices"][0]["message"]["content"]
    if isinstance(choice, list):
        choice = "".join(part.get("text", "") for part in choice if isinstance(part, dict))
    return (choice or "").strip(), data.get("usage") or {}


def marker_rate(text: str) -> float:
    low = " " + text.lower() + " "
    return sum(low.count(m) for m in FORBIDDEN_MARKERS) * 100.0 / max(len(text.split()), 1)


def openrouter_remaining(api_key: str):
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/key",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            d = json.loads(resp.read().decode("utf-8")).get("data") or {}
        return d.get("limit_remaining")
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-model", type=int, default=500)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    load_dotenv(Path(".env"))
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing OPENROUTER_API_KEY in .env")

    rem_before = openrouter_remaining(api_key)
    print(f"OpenRouter remaining before: ${rem_before:.4f}" if rem_before is not None else "OpenRouter remaining: unknown", flush=True)

    test_rows = list(read_jsonl(DATA / "test.jsonl"))
    train_docs = {r["document_id"] for r in read_jsonl(DATA / "train.jsonl")}
    dev_docs = {r["document_id"] for r in read_jsonl(DATA / "dev.jsonl")}
    train_gens = {r["model_name"] for r in read_jsonl(DATA / "train.jsonl") if r["label"]}

    sources = select_sources(test_rows, n_sources=args.per_model, seed=args.seed)
    assert len(sources) == args.per_model, f"Expected {args.per_model} sources, got {len(sources)}"
    assert not ({r["document_id"] for r in sources} & (train_docs | dev_docs)), "Leakage detected!"

    # Load resumable partial progress
    done_by_key = {}
    if PARTIAL_PATH.is_file():
        for row in read_jsonl(PARTIAL_PATH):
            done_by_key[f"{row['slot_index']}::{row['source_passage_id']}"] = row
        print(f"Resuming with {len(done_by_key)} completed records from {PARTIAL_PATH}", flush=True)

    jobs = []
    for slot_idx, (primary, fallback) in enumerate(PRIMARY_MODELS):
        assert primary not in train_gens and fallback not in train_gens
        assert "qwen" not in primary.lower() and "qwen" not in fallback.lower()
        for src in sources:
            key = f"{slot_idx}::{src['passage_id']}"
            if key not in done_by_key:
                jobs.append((slot_idx, primary, fallback, src))

    print(f"Total jobs to generate: {len(jobs)} across {len(PRIMARY_MODELS)} Unseen non-Qwen models", flush=True)
    lock = threading.Lock()
    failures = []
    completed = len(done_by_key)
    total = args.per_model * len(PRIMARY_MODELS)

    def worker(job):
        slot_idx, primary, fallback, src = job
        prompt = make_user_prompt(src["text"], src["word_count"])
        last_err = None
        for attempt in range(4):
            model_id = primary if attempt < 2 else fallback
            try:
                raw, _usage = call_openrouter(api_key, model_id, prompt)
                parsed = preprocess(raw)
                if not parsed.text or parsed.sentence_count < 2 or parsed.word_count > 208 if hasattr(parsed, "word_count") else len(parsed.text.split()) > 208:
                    last_err = f"bad_preprocess({parsed.events})"
                    continue
                if any(indicators(parsed.text).values()):
                    last_err = "residual_artifact"
                    continue
                jac = word_jaccard(parsed.text, src["text"])
                if jac > 0.85 or parsed.text.strip().casefold() == src["text"].strip().casefold():
                    last_err = f"too_similar(jac={jac:.3f})"
                    continue
                pid = "adv_" + hashlib.sha1(f"{model_id}|{src['passage_id']}".encode("utf-8")).hexdigest()[:16]
                return {
                    "slot_index": slot_idx,
                    "passage_id": pid,
                    "source_passage_id": src["passage_id"],
                    "document_id": src["document_id"],
                    "split": "test",
                    "label": 1,
                    "model_name": model_id,
                    "intervention_type": "adv_humanized",
                    "text": parsed.text,
                    "text_wseg": parsed.text_wseg,
                    "word_count": len(parsed.text.split()),
                    "sentence_count": parsed.sentence_count,
                    "jaccard_vs_human": round(jac, 4),
                    "forbidden_marker_rate": round(marker_rate(parsed.text), 4),
                }
            except urllib.error.HTTPError as e:
                last_err = f"HTTP_{e.code}"
                time.sleep(1.5 * (attempt + 1))
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
                time.sleep(1.5 * (attempt + 1))
        return {"error": last_err, "slot_index": slot_idx, "source_passage_id": src["passage_id"], "primary": primary}

    with PARTIAL_PATH.open("a", encoding="utf-8") as fh:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(worker, j) for j in jobs]
            for fut in as_completed(futs):
                res = fut.result()
                with lock:
                    if "error" in res:
                        failures.append(res)
                    else:
                        fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                        fh.flush()
                        done_by_key[f"{res['slot_index']}::{res['source_passage_id']}"] = res
                        completed += 1
                        if completed % 100 == 0 or completed == total:
                            print(f"Progress: {completed}/{total} (failures={len(failures)})", flush=True)

    final_rows = [
        {k: v for k, v in r.items() if k != "slot_index"}
        for _, r in sorted(done_by_key.items())
    ]
    # Hard verification checks
    for r in final_rows:
        assert r["document_id"] not in train_docs and r["document_id"] not in dev_docs
        assert r["model_name"] not in train_gens and "qwen" not in r["model_name"].lower()
        assert not any(indicators(r["text"]).values())
        assert r["split"] == "test" and r["label"] == 1

    tmp_out = OUT_PATH.with_suffix(".tmp.jsonl")
    with tmp_out.open("w", encoding="utf-8") as fh:
        for r in final_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp_out.replace(OUT_PATH)

    human_test = [r for r in test_rows if r["label"] == 0]
    human_mr = sum(marker_rate(r["text"]) for r in human_test) / len(human_test)
    adv_mr = sum(r["forbidden_marker_rate"] for r in final_rows) / max(len(final_rows), 1)
    adv_jac = sum(r["jaccard_vs_human"] for r in final_rows) / max(len(final_rows), 1)
    rem_after = openrouter_remaining(api_key)
    stats = {
        "total_generated": len(final_rows),
        "target_total": total,
        "failures": len(failures),
        "failure_sample": failures[:10],
        "per_model": dict(Counter(r["model_name"] for r in final_rows)),
        "unique_test_docs": len({r["document_id"] for r in final_rows}),
        "mean_word_count": round(sum(r["word_count"] for r in final_rows) / max(len(final_rows), 1), 2),
        "mean_jaccard_vs_human": round(adv_jac, 4),
        "human_forbidden_marker_rate_per_100w": round(human_mr, 4),
        "adv_forbidden_marker_rate_per_100w": round(adv_mr, 4),
        "zero_artifacts_verified": True,
        "zero_leakage_verified": True,
        "openrouter_remaining_before_usd": rem_before,
        "openrouter_remaining_after_usd": rem_after,
        "estimated_cost_usd": round(rem_before - rem_after, 4) if (rem_before is not None and rem_after is not None) else None,
    }
    STATS_PATH.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print("ADV_GEN_COMPLETE", json.dumps(stats, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
