"""Offline forensic audit. Writes only the two named reports, never a source path."""

import os
import sys

sys.dont_write_bytecode = True
os.environ.update(
    HF_HUB_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    TOKENIZERS_PARALLELISM="false",
)

import gc
import gzip
import hashlib
import json
import random
import re
import unicodedata as ud
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import FeatureUnion

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.counterfactual.aligner import segment_sentences

DATA = ROOT / "data/binary_v1"
REPORT = ROOT / "reports"
SUMMARY = REPORT / "deep_dataset_audit_summary.json"
MARKDOWN = REPORT / "DEEP_DATASET_AUDIT_PDF_TO_BINARY_V1.md"
SPLITS = ["train", "dev", "test"]
STRESS, OOD = "stress_test_p_light", "non_cs_human_ood"
FILES = SPLITS + [STRESS, OOD]
TIERS = ["g_independent", "p_heavy", "p_medium", "p_light"]
TOKEN = re.compile(r"[^\W_]+")
ALPHA = re.compile(r"[^\W_\d]+")
OLD = [
    "hoà",
    "hoá",
    "hoả",
    "hoã",
    "hoạ",
    "toà",
    "toá",
    "thuỷ",
    "thuý",
    "uỷ",
    "uý",
    "tuỳ",
    "luỹ",
    "quỳ",
    "qúy",
    "nhuỵ",
    "thuở",
    "xoá",
    "khoá",
    "thoả",
    "ngoà",
    "loà",
    "loá",
    "oà",
    "oá",
    "oả",
    "oã",
    "oạ",
]
NEW = [
    "hòa",
    "hóa",
    "hỏa",
    "hõa",
    "họa",
    "tòa",
    "tóa",
    "thủy",
    "thúy",
    "ủy",
    "úy",
    "tùy",
    "lũy",
    "quý",
    "nhụy",
    "thủa",
    "xóa",
    "khóa",
    "thỏa",
    "ngòa",
    "lòa",
    "lóa",
    "òa",
    "óa",
    "ỏa",
    "õa",
    "ọa",
]
AMBIG = {"quỳ", "qúy", "quý", "thuở", "thủa"}
SELF = re.compile(
    r"\b(chúng em|nhóm em|em xin|tác giả|đồ án|kh[óo][aá] luận|luận văn|giảng viên hướng dẫn|gvhd|em)\b",
    re.IGNORECASE,
)
LAYOUT = re.compile(r"\b(hình|bảng|sơ đồ|biểu đồ|chương|mục|phụ lục)\s+\d", re.IGNORECASE)


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8-sig"))


def rows(stem):
    path = next(p for ext in (".jsonl", ".jsonl.gz") if (p := ROOT / (str(stem) + ext)).is_file())
    with path.open("rb") as f:
        compressed = f.read(2) == b"\x1f\x8b"
    with (gzip.open if compressed else open)(path, "rt", encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def pct(n, d):
    return round(100 * n / d, 5) if d else None


def norm(text):
    return " ".join(ud.normalize("NFC", text).casefold().split())


def protect(text):
    text = re.sub(r"(?:\S+\s*)?[\w.-]+@[\w.-]+|(?:https?://|www\.)\S+|\b\d{7,}\b", "[ẩn]", text)
    text = re.sub(r"(?i)\b\S*\.pdf\b", "[ẩn]", text)
    return re.sub(r"(?i)\b(?:mssv|số điện thoại|họ và tên)\b[^.;]*", "[ẩn]", text)


def load_final():
    data = []
    for name in FILES:
        for r in rows(DATA / name):
            r["file"] = name
            data.append(r)
    return data


def trace_samples(data):
    rng = random.Random(42)
    picked = {}
    for split in SPLITS:
        pairs = defaultdict(list)
        for r in data:
            if r["file"] == split and r["label"]:
                pairs[r["source_passage_id"]].append(r)
        pool = [r for r in data if r["file"] == split and not r["label"] and r["passage_id"] in pairs]
        for h in rng.sample(sorted(pool, key=lambda r: r["passage_id"]), 5):
            pid = h["passage_id"]
            picked[pid] = (h, rng.choice(sorted(pairs[pid], key=lambda r: r["passage_id"])))
    return picked


def align_page(doc, chunk):
    pages = list(dict.fromkeys(s["page_index"] for s in chunk["source_spans"]))
    words, coords = [], []
    for page_index in pages:
        page = doc[page_index]
        for w in page.get_text("words", sort=False):
            words.append(ud.normalize("NFC", w[4]))
            coords.append((page_index, w[1] / page.rect.height, w[3] / page.rect.height))
    # Map each normalized lexical unit back to a native PDF word and bounding box.
    units = [(t, i) for i, w in enumerate(words) for t in TOKEN.findall(norm(w))]
    target = TOKEN.findall(norm(chunk["text"]))
    native = [u[0] for u in units]
    anchor = SequenceMatcher(None, target, native, autojunk=False).find_longest_match()
    lo = max(0, anchor.b - anchor.a - 24)
    hi = min(len(native), anchor.b - anchor.a + len(target) + 24)
    matcher = SequenceMatcher(None, target, native[lo:hi], autojunk=False)
    matches = [m for m in matcher.get_matching_blocks() if m.size]
    if not matches:
        return {
            "page_indices": pages,
            "pdf": "",
            "matched_pct": 0,
            "unmatched_chunk_tokens": len(target),
            "flags": {"missing_vs_pdf": True, "header_footer": None, "order_jump": None},
        }
    start = lo + matches[0].b
    end = lo + matches[-1].b + matches[-1].size
    nmatch = sum(m.size for m in matches)
    aligned = [coords[units[lo + m.b + j][1]] for m in matches for j in range(m.size)]
    jumps = sum(a[0] == b[0] and a[1] - b[1] > 0.14 for a, b in pairwise(aligned))
    gap = max((b.b - a.b - a.size for a, b in pairwise(matches)), default=0)
    diffs = [
        {
            "raw": protect(" ".join(target[i:j]))[:50],
            "pdf": protect(" ".join(native[lo + x : lo + y]))[:50],
        }
        for op, i, j, x, y in matcher.get_opcodes()
        if op != "equal" and (i != j or 0 < i < len(target))
    ]
    excerpt = " ".join(words[units[start][1] : units[end - 1][1] + 1])
    return {
        "page_indices": pages,
        "pdf": protect(excerpt)[:300],
        "matched_pct": pct(nmatch, len(target)),
        "chunk_tokens": len(target),
        "matched_tokens": nmatch,
        "unmatched_chunk_tokens": len(target) - nmatch,
        "extra_pdf_tokens_in_window": end - start - nmatch,
        "max_gap": gap,
        "upward_jumps": jumps,
        "differences": diffs,
        "flags": {
            "missing_vs_pdf": nmatch < len(target),
            "header_footer": any(y < 0.06 or z > 0.94 for _, y, z in aligned),
            "order_jump": bool(jumps or gap >= 12),
        },
    }


def trace(doc, chunk, h, ai, events, stages):
    pid = h["passage_id"]
    t = align_page(doc, chunk)
    t.update(
        split=h["split"],
        document_id=h["document_id"][:12],
        chunk_id=pid,
        raw=protect(chunk["text"])[:300],
        text=protect(h["text"])[:300],
        text_wseg=protect(h["text_wseg"])[:300],
        ai=protect(ai["text"])[:300],
        model=ai["model_name"],
        tier=ai["intervention_type"],
        ai_id=ai["passage_id"],
    )
    text = h["text"]
    t["flags"].update(
        broken_start=not text[0].isupper() and not text.startswith(('"', "(")),
        broken_end=text[-1] not in '.?!"’)',
        stage1_trim=stages[0][pid] != chunk["text"],
        stage2_changed=stages[0][pid] != stages[1][pid],
        human_trim="length_trim" in events.get(pid, []),
        ai_trim="length_trim" in events.get(ai["passage_id"], []),
    )
    return t


def pdf_lineage(data, events):
    try:
        import pymupdf as fitz
    except ImportError:
        try:
            import fitz
        except ImportError:
            raise SystemExit(
                "PDF replay requires PyMuPDF. Use an interpreter with pymupdf or fitz."
            ) from None
    fitz.TOOLS.mupdf_display_errors(False)
    fitz.TOOLS.mupdf_display_warnings(False)
    meta = read("reports/per_pdf_audit/per_pdf_audit.json")
    extraction = read("human_corpus_v2/report.json")
    path = ROOT / "Dataset_khoaluan"
    disk = set(path.rglob("*.pdf"))
    counts = Counter()
    refs = {p["digest"]: p for p in meta["per_pdf"]}
    picked = trace_samples(data)
    sample_chunks, doc_ids, per_doc = {}, {}, Counter()
    base = Counter(r["chunk_id"] for r in rows("human_corpus_v2/chunks"))
    for r in rows("human_corpus_v2/chunks_all"):
        key = r["chunk_id"]
        doc_ids[key] = r["document_id"]
        per_doc[r["document_id"]] += 1
        counts["ready"] += int(r["ready"] is True)
        if key in picked:
            sample_chunks[key] = r
    all_ids = set(doc_ids)
    counts.update(
        chunks_all=sum(per_doc.values()),
        unique_chunks=len(all_ids),
        chunk_docs=len(per_doc),
        base_rows=sum(base.values()),
        base_unique=len(base),
        base_in_all=len(all_ids & base.keys()),
        all_outside_base=len(all_ids - base.keys()),
        base_not_in_all=len(base.keys() - all_ids),
        unregistered_documents=len(per_doc.keys() - refs.keys()),
        pdf_disk=len(disk),
        pdf_index=len(refs),
        zero_chunk_docs=len(refs.keys() - per_doc.keys()),
        pdf_paths_matched=len(disk & {path / r["file"] for r in refs.values()}),
    )
    stages = []
    for folder in ("splits", "splits_clean_v2", "splits_stage2_ready"):
        files = [f"data/{folder}/{s}" for s in SPLITS]
        if folder == "splits_stage2_ready":
            files.append("data/ood_non_cs/non_cs_chunks")
        selected, ids = {}, set()
        for stem in files:
            for r in rows(stem):
                pid = r["chunk_id"]
                counts[folder + "_rows"] += 1
                counts[folder + "_wrong_document"] += doc_ids.get(pid) != r["document_id"]
                ids.add(pid)
                if pid in picked:
                    selected[pid] = r["text"]
        counts[folder + "_outside_parent"] = len(ids - all_ids)
        counts[folder + "_unique"] = len(ids)
        all_ids = ids
        stages.append(selected)
    final_h = {r["passage_id"]: r["document_id"] for r in data if not r["label"]}
    counts["human_stage2_symmetric_difference"] = len(final_h.keys() ^ all_ids)
    counts["human_wrong_document"] = sum(doc_ids.get(i) != d for i, d in final_h.items())
    traces = {}
    for digest, p in refs.items():
        filename = path / p["file"]
        counts["per_doc_count_mismatch"] += per_doc[digest] != p["total_chunks"]
        try:
            with filename.open("rb") as stream:
                valid = hashlib.file_digest(stream, "sha256").hexdigest() == digest
            counts["sha256_ok"] += valid
            if not valid:
                continue
            with fitz.open(filename) as pdf:
                counts["opened"] += 1
                counts["pages_match"] += len(pdf) == p["actual_pdf_pages"]
                for pid, (h, ai) in picked.items():
                    if h["document_id"] == digest:
                        raw = sample_chunks[pid]
                        if raw["document_id"] != digest or ai["document_id"] != digest:
                            raise ValueError("inconsistent sample join")
                        traces[pid] = trace(pdf, raw, h, ai, events, stages[1:])
        except Exception:  # noqa: BLE001 -- shield file names from library errors
            raise RuntimeError(f"PDF audit failed on anonymous document {digest[:12]}") from None
    documented = re.search(r"(\d+)\s*→\s*427", (ROOT / "docs/DATASETS.md").read_text(encoding="utf-8"))
    counts["upstream_documented"] = int(documented[1]) if documented else None
    counts["extraction_documents"] = extraction["dataset_totals"]["documents"]["documents"]
    counts["extraction_report_chunks"] = extraction["dataset_totals"]["documents"]["counts"]["chunks"]
    counts["extraction_ready"] = extraction["ready_chunks"]
    for key in ("base_chunks", "rescued_chunks"):
        counts["manifest_" + key] = sum(p[key] for p in refs.values())
    for key in ("replay_chunks_checked", "replay_chunks_passed", "scanned_or_low_text_pdfs"):
        counts["historical_" + key] = meta[key]
    return dict(counts), [traces[k] for k in picked], fitz.VersionBind


def funnel(data):
    stats = read(DATA / "dataset_stats.json")
    ledger = list(rows(DATA / "cleaning_ledger"))
    events = {r["passage_id"]: r["events"] for r in ledger}
    audit, traces, version = pdf_lineage(data, events)
    first = read("data/splits_clean_v2/stats.json")
    second = read("data/splits_stage2_ready/stats.json")
    first.pop("source_splits_dir", None)
    first.pop("leakage_audit", None)
    ai = {}
    source, generators, docs, final = {}, {}, {}, {}
    by_split = defaultdict(dict)
    for r in data:
        if not r["label"]:
            by_split[r["split"]][r["passage_id"]] = r["document_id"]
    mismatches = Counter()
    for s in SPLITS:
        tiers, models = Counter(), Counter()
        for r in rows(f"release_bundles/kaggle_dataset_gips_dora/counterfactual/{s}"):
            tiers[r["intervention_type"]] += 1
            models[r["model_name"]] += 1
            ai[r["record_id"]] = (
                s,
                r["source_document_id"],
                r["source_passage_id"],
                r["intervention_type"],
                r["model_name"],
            )
        source[s] = {"tiers": tiers, "models": models}
        generators[s] = set(models)
    for f in FILES:
        subset = [r for r in data if r["file"] == f]
        docs[f] = {r["document_id"] for r in subset}
        final[f] = {
            "total": len(subset),
            "docs": len(docs[f]),
            "human": sum(not r["label"] for r in subset),
            "ai": sum(r["label"] for r in subset),
            "origins": Counter(r["split"] for r in subset),
            "tiers": Counter(r["intervention_type"] for r in subset),
        }
        for r in subset:
            if r["label"]:
                mismatches["ai_source"] += ai.get(r["passage_id"]) != tuple(
                    r[k]
                    for k in (
                        "split",
                        "document_id",
                        "source_passage_id",
                        "intervention_type",
                        "model_name",
                    )
                )
                mismatches["unpaired_ai"] += (
                    by_split[r["split"]].get(r["source_passage_id"]) != r["document_id"]
                )
            mismatches["wrong_stress_file"] += (r["intervention_type"] == "p_light") != (f == STRESS)
            mismatches["word_count"] += len(r["text"].split()) != r["word_count"]
    mismatches["unseen_overlap"] = len((generators["train"] | generators["dev"]) & generators["test"])
    mismatches["duplicate_id"] = len(data) - len({r["passage_id"] for r in data})
    mismatches["source_ai_absent"] = len(ai.keys() - {r["passage_id"] for r in data})
    mismatches["doc_overlap"] = {
        a + "|" + b: len(docs[a] & docs[b]) for a, b in combinations(SPLITS + [OOD], 2)
    }
    tagged = Counter(e for r in ledger for e in r["events"])
    return {
        "pdf": audit,
        "pdf_engine": version,
        "stage1": first,
        "stage2": second,
        "ai_source": source,
        "final": final,
        "ledger": {
            "rows": len(ledger),
            "events": tagged,
            "dropped": sum(r["dropped"] for r in ledger),
            "matches_stats": tagged == stats["events"],
        },
        "history": {s: stats[s]["test_length_auroc"] for s in ("before", "after")},
        "checks": mismatches,
        "traces": traces,
    }, events


CODE = re.compile(
    r"\b(?:def|class|select|from|where|import|public|private|function|return)\b(?=\s)|//|\{\s*\}|=>|::",
    re.IGNORECASE,
)
DANGLING = re.compile(
    r"\b(?:như|xem|theo|trong|ở)?\s*(?:hình|bảng|sơ đồ|biểu đồ)\s*(?:dưới đây|sau|trên|bên dưới|bên trên|\d+(?:\.\d+)*)\s*(?:[.:!?]|$)",
    re.IGNORECASE,
)
PUNCT = {
    "empty_parentheses": r"\(\s*\)",
    "empty_brackets": r"\[\s*\]",
    "comma_dot": r",\s*\.",
    "multi_dot": r"\.{2,}",
    "double_semicolon": r";;",
    "double_comma": r",,",
    "colon_dot": r":\s*\.",
    "leading_stray": r"^[.,;:!?\])}]",
    "trailing_stray": r"[,;:({\[]$",
}
PUNCT = {k: re.compile(v) for k, v in PUNCT.items()}
OPERATORS = re.compile(r"<=|>=|[=+%]")
NON_LATIN = re.compile(r"[^\x00-\x7f]")
ACRONYMS = {
    "cntt",
    "csdl",
    "hcm",
    "tp",
    "ql",
    "gv",
    "sv",
    "hs",
    "nv",
    "đh",
    "tv",
    "đt",
    "tt",
    "gd",
    "kt",
    "kh",
    "cn",
    "ttlt",
    "pgs",
    "ts",
    "ths",
    "ks",
    "stt",
    "vd",
    "đvt",
    "ms",
    "mh",
    "nsd",
    "cs",
    "dl",
    "http",
    "https",
    "www",
    "html",
    "css",
    "xml",
    "js",
    "php",
    "sql",
    "db",
    "tcp",
    "ftp",
    "ssh",
    "smtp",
    "ssl",
    "gps",
    "gsm",
    "cd",
    "dvd",
    "usb",
    "cpu",
    "ram",
    "rom",
    "hdd",
    "lcd",
    "pdf",
    "jpg",
    "png",
    "txt",
    "rgb",
    "url",
    "mvc",
    "rdf",
    "sdk",
    "jdk",
    "jsp",
    "asp",
    "dll",
    "vb",
    "cpp",
    "vbscript",
    "vpn",
    "dns",
    "dhcp",
    "jwt",
    "xss",
    "udp",
    "gprs",
    "sms",
    "ttl",
    "tls",
    "htm",
    "rss",
    "ng",
    "vn",
    "vnd",
    "đhqg",
    "khtn",
    "sđt",
    "cmt",
    "cmnd",
    "cccd",
}
ONSETS = {
    "b",
    "c",
    "ch",
    "d",
    "đ",
    "g",
    "gh",
    "gi",
    "h",
    "k",
    "kh",
    "l",
    "m",
    "n",
    "ng",
    "ngh",
    "nh",
    "p",
    "ph",
    "q",
    "qu",
    "r",
    "s",
    "t",
    "th",
    "tr",
    "v",
    "x",
} | {""}
CODAS = {"", "c", "ch", "m", "n", "ng", "nh", "p", "t"}
ENGLISH = {
    "the",
    "and",
    "or",
    "in",
    "for",
    "of",
    "with",
    "by",
    "on",
    "at",
    "to",
    "into",
    "from",
    "is",
    "be",
    "as",
    "this",
    "that",
    "a",
    "an",
    "are",
    "function",
    "object",
    "data",
    "class",
    "table",
    "server",
    "user",
    "web",
    "application",
    "information",
    "system",
    "model",
    "database",
    "password",
    "file",
    "code",
    "service",
    "services",
    "network",
    "design",
    "software",
    "test",
    "html",
    "http",
    "java",
    "computer",
    "language",
    "method",
    "process",
    "management",
    "interface",
    "access",
    "internet",
    "email",
    "window",
    "windows",
    "text",
    "client",
    "public",
    "private",
    "return",
    "use",
    "name",
    "type",
    "input",
    "output",
    "control",
    "view",
    "page",
    "new",
    "list",
    "value",
    "button",
    "true",
    "false",
    "search",
    "get",
    "set",
    "update",
    "delete",
    "select",
    "add",
    "image",
    "time",
    "string",
    "address",
    "link",
    "login",
    "online",
    "number",
    "create",
    "mobile",
    "default",
    "form",
    "group",
}
COMPOUNDS = [
    "công nghệ thông tin",
    "cơ sở dữ liệu",
    "hệ điều hành",
    "hệ thống",
    "dữ liệu",
    "thông tin",
    "công nghệ",
    "máy tính",
    "phần mềm",
    "phần cứng",
    "ứng dụng",
    "giao diện",
    "xử lý",
    "truy vấn",
    "quản lý",
    "đăng nhập",
    "người dùng",
    "người sử dụng",
    "mạng máy tính",
    "thuật toán",
    "mô hình",
    "chức năng",
    "đối tượng",
    "máy chủ",
    "đường dẫn",
    "thiết kế",
    "chương trình",
    "điện tử",
    "lập trình",
    "bảo mật",
    "tập tin",
    "kiểm tra",
    "điều khiển",
    "trang web",
    "tài khoản",
    "truy cập",
    "thực hiện",
    "kết nối",
    "thư viện",
    "tìm kiếm",
    "xây dựng",
    "phân tích",
    "học máy",
    "trí tuệ nhân tạo",
    "khoa học máy tính",
    "mạng nơ ron",
    "điện toán đám mây",
    "khai phá dữ liệu",
    "công nghệ phần mềm",
    "thiết bị di động",
    "phân tích dữ liệu",
    "hệ quản trị",
    "lập trình viên",
    "mô hình hóa",
    "xử lý ảnh",
    "học sâu",
    "an toàn thông tin",
    "hệ thống thông tin",
    "xử lý ngôn ngữ",
    "kỹ thuật số",
    "thương mại điện tử",
    "mạng xã hội",
    "phần mềm quản lý",
    "dịch vụ web",
    "trình duyệt",
    "đăng ký",
    "kết xuất",
    "hệ cơ sở dữ liệu",
    "mã nguồn",
    "địa chỉ",
    "trang chủ",
    "máy khách",
    "hệ chuyên gia",
    "mật khẩu",
    "tên đăng nhập",
    "ứng dụng web",
    "lưu trữ",
    "tài nguyên",
    "tên miền",
]
TERM = re.compile(
    r"(?<!\w)(?=("
    + "|".join(t.replace(" ", "[ _]") for t in sorted(COMPOUNDS, key=len, reverse=True))
    + r")(?!\w))"
)
WSEG_BAD = re.compile(r"\w[,.!?;:]\w|[^\w\s]_|_[^\w\s]|__|(?:^|\s)_|_(?:\s|$)")
WSEG_CODE = re.compile(r"\b[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+\b")
WSEG_SPACE = re.compile(r"(?:^|\s)[,.;:!?](?=\s|$)")
ONLY_LETTER = re.compile(r"^[^\W\d_]+$")
VOWELS = re.compile("[aeiouy]+")
FOLD = {
    ord(c): ud.normalize("NFD", c)[0]
    for c in "áàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵ"
}


def suspicious(word):
    lower = word.lower()
    if len(lower) < 2 or lower in ACRONYMS or word.isupper():
        return None
    bare = lower.translate(FOLD)
    m = VOWELS.search(bare)
    if not m:
        return "vowelless"
    if not lower.isascii() and (bare[: m.start()] not in ONSETS or bare[m.end() :] not in CODAS):
        return "odd_cluster"
    return None


def unbalanced(text):
    depth = 0
    for c in text:
        depth += (c == "(") - (c == ")")
        if depth < 0:
            return True
    return bool(depth)


def proxy(text, width):
    # Transparent character-budget sensitivity model, no fitted tokenizer parameters.
    return 2 + sum((len(unit) + width - 1) // width for unit in re.findall(r"\w+|[^\w\s]", text))


def tokenizer_lengths(data):
    hub = Path(
        os.getenv("HF_HUB_CACHE", Path(os.getenv("HF_HOME", Path.home() / ".cache/huggingface")) / "hub")
    )
    result = {}
    for model, field in [
        ("vinai/phobert-base-v2", "text_wseg"),
        ("FacebookAI/xlm-roberta-large", "text"),
    ]:
        tokenizer = None
        error = "Không tìm thấy bộ tách đơn vị trong bộ nhớ đệm cục bộ."
        if (hub / ("models--" + model.replace("/", "--"))).exists() or os.getenv("TRANSFORMERS_CACHE"):
            try:
                from transformers import AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(
                    model, local_files_only=True, use_fast=field == "text"
                )
            except (OSError, ImportError, ValueError, RuntimeError) as ex:
                error = type(ex).__name__
        meta = {
            "field": field,
            "method": "exact" if tokenizer else "estimate (offline)",
            "reason": None if tokenizer else error,
            "groups": {},
        }
        texts = [r[field] for r in data]
        if tokenizer:
            lengths = [
                len(x)
                for i in range(0, len(texts), 256)
                for x in tokenizer(
                    texts[i : i + 256], truncation=False, add_special_tokens=True, verbose=False
                )["input_ids"]
            ]
        else:
            lengths = [proxy(x, 7) for x in texts]
            alt = {w: np.array([proxy(x, w) for x in texts]) for w in (5, 9)}
        lens = np.array(lengths)
        for name in ["all", *FILES, "human", "ai", *TIERS]:
            mask = np.array(
                [
                    name in ("all", r["file"], "ai" if r["label"] else "human", r["intervention_type"])
                    for r in data
                ]
            )
            vals = lens[mask]
            count = int((vals > 256).sum())
            m = {
                "n": len(vals),
                "gt256": count,
                "pct": pct(count, len(vals)),
                "mean": float(vals.mean()),
                "p50": float(np.median(vals)),
                "p90": float(np.percentile(vals, 90)),
                "max": int(vals.max()),
            }
            if not tokenizer:
                m["sensitivity_pct"] = {
                    str(w): pct(int((arr[mask] > 256).sum()), len(vals)) for w, arr in alt.items()
                }
            meta["groups"][name] = m
        result[model] = meta
    return result


def scan(data, events):
    groups = defaultdict(
        lambda: {"n": 0, "occurrences": Counter(), "passages": Counter(), "tones": Counter()}
    )
    examples = defaultdict(Counter)
    terms = defaultdict(Counter)
    issue_ids = defaultdict(list)
    tones = set(OLD + NEW)
    for r in data:
        text, seg = r["text"], r["text_wseg"]
        pid = r["passage_id"]
        words = TOKEN.findall(text)
        alpha = ALPHA.findall(text)
        cnt = Counter()
        marks = Counter()
        for word in alpha:
            low = word.lower()
            if low in tones:
                marks[low] += 1
            if word.isascii():
                cnt["ascii_alpha"] += 1
                cnt["english_proxy"] += int(low in ENGLISH)
            problem = suspicious(word)
            if problem:
                cnt[problem] += 1
                examples[problem][low] += 1
        cnt["old"] = sum(marks[k] for k in OLD)
        cnt["new"] = sum(marks[k] for k in NEW)
        cnt["old_strict"] = sum(marks[k] for k in OLD if k not in AMBIG)
        cnt["new_strict"] = sum(marks[k] for k in NEW if k not in AMBIG)
        for c in NON_LATIN.findall(text):
            if ud.category(c).startswith("M") or c in "´ˋˊˆ˙˜¸˚":
                cnt["stray_mark"] += 1
            if 0xE000 <= ord(c) <= 0xF8FF:
                cnt["private_use"] += 1
            if "LATIN" not in ud.name(c, ""):
                cnt["non_latin"] += 1
                examples["non_latin"][f"U+{ord(c):04X} {c}"] += 1
        cnt.update(
            {
                "word_count": len(text.split()),
                "wseg_count": len(seg.split()),
                "lexical": len(words),
                "alpha": len(alpha),
                "chars": len(text),
                "digits": sum(c.isdigit() for c in text),
                "math": len(OPERATORS.findall(text)),
                "code": len(CODE.findall(text)),
                "layout": len(LAYOUT.findall(text)),
                "dangling": len(DANGLING.findall(text)),
                "self": len(SELF.findall(text)),
                "quote": text.count('"') % 2,
                "parenthesis": int(unbalanced(text)),
                "short": int(r["word_count"] < 30),
                "single": int(r["sentence_count"] < 2),
                "seg_space": len(WSEG_SPACE.findall(seg)),
                "seg_glue": len(WSEG_BAD.findall(seg)),
                "joined_tokens": sum("_" in x for x in seg.split()),
            }
        )
        for k, reg in PUNCT.items():
            cnt[k] = len(reg.findall(text))
        cnt["any_punct"] = int(any(cnt[k] for k in [*PUNCT, "quote", "parenthesis"]))
        for pat, key in ((CODE, "code"), (SELF, "self"), (LAYOUT, "layout")):
            examples[key].update(w.strip().lower() for w in pat.findall(text))
        for m in TERM.finditer(seg.lower()):
            actual = m[1]
            term = actual.replace("_", " ")
            terms[term][actual] += 1
            if " " in actual:
                cnt["seg_split_term"] += 1
        for unit in WSEG_CODE.findall(seg):
            if any(
                w.lower() in ENGLISH or w.isupper() or any(c.isdigit() for c in w)
                for w in unit.split("_")
            ):
                cnt["seg_english"] += 1
                examples["seg_english"][unit] += 1
        sentences = [norm(s) for s in segment_sentences(text)]
        cnt["repeat"] = len(sentences) - len(set(sentences))
        cnt["sentence_count_mismatch"] = int(len(sentences) != r["sentence_count"])
        for key in ("short", "single", "repeat", "private_use", "sentence_count_mismatch"):
            if cnt[key]:
                issue_ids[key].append(pid)
        for key in ("old", "old_strict", "self", "layout"):
            r[key] = cnt[key]
        labels = {
            "all",
            r["file"],
            "ai" if r["label"] else "human",
            r["intervention_type"],
            r["file"] + "/" + r["intervention_type"],
            r["file"] + ("/AI" if r["label"] else "/H"),
        }
        if r["file"] in SPLITS:
            labels.add("main_ai" if r["label"] else "main_human")
        if r["file"] == STRESS:
            labels.add("light_" + r["split"])
        for label in labels:
            g = groups[label]
            g["n"] += 1
            g["occurrences"].update(cnt)
            g["passages"].update(k for k, v in cnt.items() if v)
            g["tones"].update(marks)
    keys = set(groups["all"]["occurrences"]) | {
        "odd_cluster",
        "vowelless",
        "non_latin",
        "stray_mark",
        "private_use",
        "seg_english",
        "seg_split_term",
    }
    for g in groups.values():
        c = g["occurrences"]
        for k in sorted(keys):
            c.setdefault(k, 0)
            g["passages"].setdefault(k, 0)
        g["passage_pct"] = {k: pct(n, g["n"]) for k, n in g["passages"].items()}
        g["tones"] = {k: g["tones"][k] for k in OLD + NEW}
        g["old_ratio"] = c["old"] / (c["old"] + c["new"]) if c["old"] + c["new"] else None
        g["old_strict_ratio"] = c["old_strict"] / max(1, c["old_strict"] + c["new_strict"])
        g["ratios_pct"] = {
            a: pct(c[a], c[b])
            for a, b in [
                ("ascii_alpha", "alpha"),
                ("english_proxy", "alpha"),
                ("digits", "chars"),
                ("math", "chars"),
                ("joined_tokens", "wseg_count"),
                ("wseg_count", "word_count"),
            ]
        }
    single = set(issue_ids["single"])
    logged = {key for key, v in events.items() if "short_sentence_exception" in v}
    short = set(issue_ids["short"])
    broken = []
    for term, variants in terms.items():
        split = [(n, t) for t, n in variants.items() if " " in t]
        if split:
            broken.append(
                {
                    "term": term,
                    "example": max(split)[1],
                    "split": sum(n for n, t in split),
                    "total": sum(variants.values()),
                    "variants": dict(variants),
                }
            )
    return {
        "groups": groups,
        "issue_ids": issue_ids,
        "exceptions": {
            "observed": len(single),
            "ledger": len(logged),
            "intersection": len(single & logged),
            "observed_only": sorted(single - logged),
            "ledger_only": sorted(logged - single),
            "short_and_logged": len(logged & short),
            "short_and_single": len(short & single),
        },
        "examples": {k: v.most_common(20) for k, v in examples.items()},
        "compounds": sorted(broken, key=lambda x: -x["split"]),
        "token_lengths": tokenizer_lengths(data),
    }


def deduplicate(data):
    """Exhaustive prefix join. J>=4/5 requires at least ceil(4n/5) common shingles
    on BOTH sides. Their ordered prefixes of size n-ceil(4n/5)+1 must intersect.
    Candidate verification uses actual 5-tuples, never a hash estimate.
    """
    exact = defaultdict(list)
    vocab = Counter()
    for i, r in enumerate(data):
        key = norm(r["text"])
        exact[key].append(i)
        vocab.update(TOKEN.findall(key))
    rank = {w: i for i, (w, _) in enumerate(reversed(vocab.most_common()))}
    tokens = [[rank[w] for w in TOKEN.findall(norm(r["text"]))] for r in data]
    del vocab, rank

    def shingles(i):
        a = tokens[i]
        return set(zip(a, a[1:], a[2:], a[3:], a[4:]))

    def describe(i, j, sim):
        a, b = data[i], data[j]
        return {
            "files": [a["file"], b["file"]],
            "splits": [a["split"], b["split"]],
            "ids": [a["passage_id"], b["passage_id"]],
            "types": [a["intervention_type"], b["intervention_type"]],
            "same_source": a["source_passage_id"] == b["source_passage_id"],
            "jaccard": sim,
        }

    exact_pairs = [
        describe(i, j, 1.0) for grp in exact.values() if len(grp) > 1 for i, j in combinations(grp, 2)
    ]
    del exact
    index = defaultdict(list)
    sizes = []
    near = []
    candidates = 0
    for j in range(len(data)):
        b = shingles(j)
        n = len(b)
        sizes.append(n)
        if not n:
            continue
        matches = set()
        for token in sorted(b)[: n // 5 + 1]:
            group = index[token]
            matches.update(group)
            group.append(j)
        for i in sorted(matches):
            m = sizes[i]
            if min(m, n) * 5 < max(m, n) * 4:
                continue
            candidates += 1
            inter = len(shingles(i) & b)
            union = m + n - inter
            if 5 * inter >= 4 * union:
                near.append(describe(i, j, inter / union))

    def summarize(pairs):
        file_pairs = Counter("|".join(p["files"]) for p in pairs)
        split_pairs = Counter("|".join(sorted(p["splits"])) for p in pairs)
        core = [p for p in pairs if STRESS not in p["files"]]
        return {
            "n": len(pairs),
            "cross_source_split": sum(a != b for a, b in (p["splits"] for p in pairs)),
            "by_file": {
                f"{a}|{b}": file_pairs[f"{a}|{b}"] for i, a in enumerate(FILES) for b in FILES[i:]
            },
            "by_original_split": split_pairs,
            "same_source": sum(p["same_source"] for p in pairs),
            "core_pairs": len(core),
            "core_cross": sum(p["files"][0] != p["files"][1] for p in core),
            "core_ids": len({i for p in core for i in p["ids"]}),
            "all_ids": len({i for p in pairs for i in p["ids"]}),
            "type_pairs": Counter("|".join(p["types"]) for p in pairs),
            "pairs": pairs,
        }

    return {
        "exact": summarize(exact_pairs),
        "jaccard_ge_0.8": summarize(near),
        "verified_candidates": candidates,
        "empty_shingle_sets": sizes.count(0),
    }


def structure(data):
    table = {}
    for split in SPLITS:
        block = [r for r in data if r["split"] == split]
        human = [r for r in block if not r["label"]]
        main = [r for r in block if r["label"] and r["file"] != STRESS]

        def describe(group, human=human):
            lengths = [r["word_count"] for r in group]
            sentences = [r["sentence_count"] for r in group]
            auc = roc_auc_score(
                [0] * len(human) + [1] * len(group), [r["word_count"] for r in human] + lengths
            )
            return {
                "n": len(group),
                "mean": float(np.mean(lengths)),
                "max": max(lengths),
                "sentence_mean": float(np.mean(sentences)),
                "avg_words_per_sentence": sum(lengths) / sum(sentences),
                "avg_passage_wps": float(np.mean(np.divide(lengths, sentences))),
                "length_auroc": float(auc),
                **{f"p{x}": float(np.percentile(lengths, x)) for x in (10, 50, 90)},
            }

        groups = {"human": human, "main_ai": main}
        for m in sorted({r["model_name"] for r in main}):
            groups[m] = [r for r in main if r["model_name"] == m]
        for t in TIERS:
            groups[t] = [r for r in block if r["intervention_type"] == t]
        desc = {k: describe(v) for k, v in groups.items()}
        for k, m in desc.items():
            if k not in ["human", "p_light"]:
                m["excess_contribution"] = (m["length_auroc"] - 0.5) * m["n"] / len(main)
        sample = human + main
        y = [r["label"] for r in sample]
        cues = {}
        for key in ("old", "old_strict", "self", "layout"):
            raw = [r[key] for r in sample]
            present = np.array(raw) > 0
            auc = float(roc_auc_score(y, present))
            cues[key] = {
                "human_pct": pct(int(present[: len(human)].sum()), len(human)),
                "ai_pct": pct(int(present[len(human) :].sum()), len(main)),
                "presence_auroc": auc,
                "absence_auroc": 1 - auc,
                "best_direction_auroc": max(auc, 1 - auc),
                "count_auroc": float(roc_auc_score(y, raw)),
            }
        openings = {}
        for name, pat in [
            ("Trong", r"^trong\s"),
            ("Trong bối cảnh / Trong lĩnh vực", r"^trong (?:bối cảnh|lĩnh vực)\b"),
            ("Khoa học máy tính và Công nghệ Thông tin", r"khoa học máy tính và công nghệ thông tin"),
            ("nhằm", r"\bnhằm\b"),
            ("đồng thời", r"\bđồng thời\b"),
        ]:
            pattern = re.compile(pat, re.IGNORECASE)
            c = [int(bool(pattern.search(r["text"]))) for r in sample]
            openings[name] = {
                "human": sum(c[: len(human)]),
                "ai": sum(c[len(human) :]),
                "auroc": float(roc_auc_score(y, c)),
            }
        table[split] = {"distributions": desc, "single_cues": cues, "openings": openings}
    return table


def classify(term, kind="word"):
    s = term.strip().casefold()
    if s in (
        "công nghệ",
        "thông tin",
        "tính và",
        "học máy",
        "máy tính",
        "nghệ",
        "khoa",
        "khoa học",
        "nghệ thông",
        "máy",
        "học",
        "và công",
        "h t",
        "t erp",
        "thông",
        "hệ thống",
        "công ty",
        "công",
        "trúc",
        "cấu trúc",
    ):
        return "miền"
    if s in (
        "lĩnh",
        "vực",
        "bối",
        "cảnh",
        "trong bối",
        "trong lĩnh",
        "lĩnh vực",
        "bối cảnh",
        "tron",
        "tro",
    ):
        return "mở đoạn"
    if s in (
        "thì",
        "sẽ",
        "ta",
        "hay",
        "vì",
        "vậy",
        "bạn",
        "chúng ta",
        "tất cả",
        "nếu",
        "nó",
        "ví dụ",
        "phải",
        "ta có",
        "nào",
        "mình",
        "những",
        "đóng vai",
        "vai trò",
        "mà còn",
        "đồng",
        "trò",
        "vai",
        "trọng",
        "quan trọng",
        "thường",
    ):
        return "văn phong"
    if any(w in OLD for w in ALPHA.findall(s)):
        return "dấu"
    if SELF.search(s) or s in ("luận", "nhóm", "chúng tôi", "của em", "đồ", "án", "khóa", "luận án"):
        return "tự chỉ"
    if re.search(r"\b(hình|bảng|chương|mục|sơ đồ|biểu đồ|phụ lục)\b|\d", s):
        return "bố cục/số"
    if re.search(
        r"\b(java|sql|web|android|oracle|windows|php|hadoop|mysql|cntt|csdl|html|server|http|website|ngành|thư viện|sinh viên|khách hàng)\b",
        s,
    ):
        return "miền"
    if kind == "char" and re.search(r"[^\w\s]", s):
        return "dấu câu"
    if kind == "char":
        return "mảnh chữ"
    if s in ("trong bối", "bối cảnh", "trong lĩnh", "lĩnh vực", "trong kỷ", "kỷ nguyên"):
        return "mở đoạn"
    if re.search(
        r"\b(qua đó|nhằm|đồng thời|hơn nữa|tuy nhiên|bên cạnh|do đó|từ đó|nhờ đó|vì vậy|cũng như|cũng|hoặc|và|nhưng|giúp|để|giữa|như|các|của|cho|khi|một|trong|với|này|đó|được|đến|ra|đang|là|có|thì|nên|sẽ|về|trên|theo|còn|rằng|cần|rất|không|tại|đã|việc|sự|khả năng|quá trình|hiệu quả|đảm bảo|bảo đảm|tối ưu|nâng cao|đóng vai|vai trò|quan trọng|thông qua|tăng cường|hỗ trợ|mang lại|góp phần|đặc biệt|chẳng hạn|cụ thể|phù hợp|thay vì|chủ yếu|thường|bao gồm)\b",
        s,
    ):
        return "văn phong"
    return "ngữ cảnh"


def monroe(block, cased):
    # Use the pooled background to distribute 1,000 pseudo-observations.
    cv = CountVectorizer(lowercase=not cased, ngram_range=(1, 2), min_df=10, token_pattern=r"(?u)\b\w+\b")
    mat = cv.fit_transform(r["text"] for r in block)
    names = cv.get_feature_names_out()
    a = np.array([bool(r["label"]) for r in block])
    h = ~a
    ca = np.asarray(mat[a].sum(axis=0)).ravel()
    ch = np.asarray(mat[h].sum(axis=0)).ravel()
    da = mat[a].getnnz(axis=0)
    dh = mat[h].getnnz(axis=0)
    prior = 1000 * (ca + ch) / (ca + ch).sum()
    ya, yh = ca + prior, ch + prior
    delta = np.log(ya / (ya.sum() - ya)) - np.log(yh / (yh.sum() - yh))
    z = delta / np.sqrt(1 / ya + 1 / yh)

    def record(i):
        word = str(names[i])
        return {
            "term": word,
            "cue": classify(word),
            "z": float(z[i]),
            "log_odds": float(delta[i]),
            "human_tf": int(ch[i]),
            "ai_tf": int(ca[i]),
            "human_df": int(dh[i]),
            "ai_df": int(da[i]),
            "human_pct": pct(int(dh[i]), int(h.sum())),
            "ai_pct": pct(int(da[i]), int(a.sum())),
        }

    order = np.argsort(z, kind="stable")
    result = {
        "retained_features": len(names),
        "n_human": int(h.sum()),
        "n_ai": int(a.sum()),
        "tf_human": int(ch.sum()),
        "tf_ai": int(ca.sum()),
        "prior_mass": 1000,
        "min_df": 10,
    }
    for label, indices in (("human", order), ("ai", order[::-1])):
        result[label] = [record(i) for i in indices[:40]]
        for n in (1, 2):
            chosen = []
            for i in indices:
                if len(names[i].split()) == n:
                    chosen.append(record(i))
                if len(chosen) == 40:
                    break
            result[f"{label}_{n}gram"] = chosen
    return result


def diagnostic(data):
    tr = [r for r in data if r["file"] == "train"]
    vector = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), lowercase=False)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=False)),
        ]
    )
    y = [r["label"] for r in tr]
    x = vector.fit_transform([r["text"] for r in tr])
    classifier = LogisticRegression(
        class_weight="balanced", solver="liblinear", dual=True, random_state=42, max_iter=600
    )
    classifier.fit(x, y)
    del x
    names = vector.get_feature_names_out()
    weight = classifier.coef_.ravel()
    order = np.argsort(weight)

    def feature(i):
        kind, term = names[i].split("__", 1)
        return {"term": term, "kind": kind, "cue": classify(term, kind), "coef": float(weight[i])}

    result = {
        "n_fit": len(tr),
        "n_features": len(names),
        "iterations": int(classifier.n_iter_[0]),
        "intercept": float(classifier.intercept_[0]),
        "ai": [feature(i) for i in order[::-1][:25]],
        "human": [feature(i) for i in order[:25]],
    }

    def metrics(labels, scores):
        return {
            "accuracy": float(accuracy_score(labels, scores >= 0)),
            "macro_f1": float(f1_score(labels, scores >= 0, average="macro")),
            "auroc": float(roc_auc_score(labels, scores)),
            "human_accuracy": float(np.mean(scores[labels == 0] < 0)),
        }

    for split in SPLITS:
        block = [r for r in data if r["file"] == split]
        labels = np.array([r["label"] for r in block])
        scores = np.concatenate(
            [
                classifier.decision_function(vector.transform([r["text"] for r in block[i : i + 1024]]))
                for i in range(0, len(block), 1024)
            ]
        )
        out = metrics(labels, scores)
        per = {}
        for name in sorted({r["model_name"] for r in block if r["label"]}):
            idx = np.array([not r["label"] or r["model_name"] == name for r in block])
            per[name] = metrics(labels[idx], scores[idx])
        result[split] = {
            "pooled": out,
            "per_model": per,
            "generator_mean": {k: float(np.mean([v[k] for v in per.values()])) for k in out},
        }
    return result


def lexical(data):
    results = {}
    for split in ("train", "test"):
        subset = [r for r in data if r["file"] == split]
        results[split] = {}
        for cased in (True, False):
            print("Monroe", split, "cased" if cased else "uncased", flush=True)
            results[split]["cased" if cased else "uncased"] = monroe(subset, cased)
            gc.collect()
    print("TF-IDF + logistic regression", flush=True)
    results["logistic"] = diagnostic(data)
    return results


DISPLAY = {
    "train": "Train",
    "test": "Test",
    "dev": "Dev",
    STRESS: "Sửa nhẹ",
    OOD: "Ngoài CNTT",
    "human": "Người",
    "ai": "AI (cả sửa nhẹ)",
    "main_human": "Người CNTT",
    "main_ai": "AI chính",
    "all": "Toàn bộ",
    "g_independent": "Viết độc lập",
    "p_heavy": "Sửa nhiều",
    "p_medium": "Sửa vừa",
    "p_light": "Sửa nhẹ",
}


def vi(x, places=0):
    if x is None:
        return "—"
    return f"{x:,.{places}f}".translate(str.maketrans(",.", ".,"))


def percent(n, d=None):
    return vi(pct(n, d) if d is not None else n, 2) + "%" if n is not None and d != 0 else "—"


def table(headers, body):
    def line(values):
        return (
            "| "
            + " | ".join(
                str(v).replace("|", r"\|").replace("\n", " ").replace("<", "&lt;") for v in values
            )
            + " |"
        )

    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(r) for r in body)])


def output_a(a):
    p, f, s = a["pdf"], a["stage1"], a["stage2"]
    final = a["final"]
    emit = []
    add = emit.append
    add("## A. Từ tài liệu gốc đến đoạn dùng để huấn luyện")
    add(
        "Tỷ lệ ở mỗi dòng dùng đúng đơn vị của dòng đó. Một tài liệu có thể cho nhiều đoạn. "
        "Một đoạn gốc cũng có thể sinh nhiều bản AI, nên không lấy số bản AI chia số tài liệu để gọi là tỷ lệ giữ."
    )
    add(table(["Công đoạn", "Đơn vị", "Đầu vào", "Kết quả", "Tỷ lệ"], a["funnel_table"]))
    add(
        f"**Đối chiếu nguồn.** Tài liệu mô tả nhắc đến {p['upstream_documented']} luận văn/đồ án. "
        f"Thư mục hiện có {p['pdf_disk']} PDF. Cả {p['sha256_ok']} tệp khớp mã SHA-256, {p['opened']} mở được, "
        f"{p['pages_match']} khớp số trang. Có {p['zero_chunk_docs']} tài liệu không cho đoạn nào. "
        f"Kiểm tra trước đây ghi nhận {p['historical_scanned_or_low_text_pdfs']} bản quét hoặc quá ít chữ, "
        f"khớp {vi(p['historical_replay_chunks_passed'])}/{vi(p['historical_replay_chunks_checked'])} đoạn khi đọc lại. "
        "Đó là kết quả lịch sử, khác với 15 mẫu kiểm tra trực tiếp ở dưới."
    )
    add(
        f"**Vì sao số đoạn khác nhau?** Báo cáo trích xuất ghi {vi(p['extraction_report_chunks'])} đoạn. "
        f"Tệp cơ sở thực có {vi(p['base_rows'])} dòng, trong đó {vi(p['base_in_all'])} mã xuất hiện trong tệp hợp nhất, "
        f"{p['base_not_in_all']} mã vắng mặt. Thêm {vi(p['all_outside_base'])} mã ngoài tệp cơ sở, đúng bằng số đoạn phục hồi "
        f"trong bảng kiểm PDF. Tệp hợp nhất và bộ chia ban đầu cùng có {vi(p['chunks_all'])} mã. "
        "Cờ ready thuộc lần trích xuất, không thể dùng để suy ra số đoạn qua bộ lọc giai đoạn 2. "
        "Chưa có bằng chứng giải thích hết chênh lệch của báo cáo cũ."
    )
    add(
        f"Giai đoạn 1 sửa {vi(f['trimmed_trailing_colon_chunks'])} đoạn có phần dẫn kết thúc bằng dấu hai chấm. "
        "Các lý do loại có thể cùng xuất hiện trên một đoạn, nên tổng cột lý do có thể lớn hơn số đoạn bị loại."
    )
    reasons = {
        "trailing_colon_leadin": "Phần dẫn có dấu hai chấm",
        "broken_vietnamese_syllable_cmap": "Âm tiết lỗi do ánh xạ chữ",
        "isolated_consonant_cmap_fragments": "Phụ âm bị tách",
        "non_vietnamese": "Khác tiếng Việt",
        "dropped_numeric_year_cmap": "Lỗi số năm",
        "front_or_reference_leak": "Trang đầu hoặc tài liệu tham khảo",
        "cross_split_exact_duplicate": "Trùng hoàn toàn giữa tập",
        "within_split_exact_duplicate": "Trùng hoàn toàn trong tập",
        "cross_split_near_duplicate": "Gần trùng giữa tập",
        "starts_lower": "Mở đầu bằng chữ thường",
        "approx_tokens_below_48": "Dưới 48 đơn vị ước tính",
        "sentence_count_below_2": "Dưới hai câu",
        "glued_vietnamese_syllables": "Âm tiết dính nhau",
        "trailing_ellipsis": "Dấu ba chấm cuối đoạn",
        "weird_glyphs_or_dividers": "Ký tự hoặc đường phân cách lạ",
        "broken_hyphen_space": "Gạch nối cách sai",
        "acknowledgement_or_dangling_figure": "Lời cảm ơn hoặc tham chiếu hình rời",
    }
    add(
        table(
            ["Giai đoạn", "Lý do", "Lượt"],
            [
                (i, reasons.get(k, k), vi(n))
                for i, counts in enumerate([f["quarantine_reasons"], s["rejection_reasons"]], 1)
                for k, n in Counter(counts).most_common()
            ],
        )
    )
    add("### Phân bố bản AI trước khi tách kiểm tra sửa nhẹ")
    add(
        table(
            ["Tập", "Số mô hình", *TIERS, "Tổng"],
            [
                (
                    DISPLAY[k],
                    len(v["models"]),
                    *(vi(v["tiers"][t]) for t in TIERS),
                    vi(sum(v["tiers"].values())),
                )
                for k, v in a["ai_source"].items()
            ]
            + [
                [
                    "Tổng",
                    len({m for v in a["ai_source"].values() for m in v["models"]}),
                    *(vi(n) for n in a["tier_totals"].values()),
                    vi(sum(a["tier_totals"].values())),
                ]
            ],
        )
    )
    add("### Bộ dữ liệu sau xử lý")
    add(
        table(
            ["Tập", "Tài liệu", "Người", "AI", "Tổng"],
            [
                (DISPLAY[k], *(vi(v[x]) for x in ("docs", "human", "ai", "total")))
                for k, v in final.items()
            ],
        )
    )
    l = a["ledger"]
    add(
        "Sửa nhẹ giữ nhãn tập gốc theo thứ tự Train / Dev / Test là "
        + " / ".join(vi(final[STRESS]["origins"][k]) for k in SPLITS)
        + ". Khi đánh giá chỉ dùng phần Test. "
        "Các tài liệu của tập sửa nhẹ đã nằm trong ba tập chính."
    )
    add(
        f"Nhật ký có {vi(l['rows'])} bản ghi, loại {l['dropped']} đoạn. Một đoạn có thể có nhiều sự kiện. "
        f"Số sự kiện {'khớp' if l['matches_stats'] else 'không khớp'} thống kê đã lưu."
    )
    event_labels = {
        "terminal_period": "Thêm dấu chấm",
        "short_sentence_exception": "Ngoại lệ dưới hai câu",
        "length_trim": "Rút theo ranh giới câu",
        "terminal_exception": "Ngoại lệ cuối đoạn",
    }
    add(
        table(
            ["Sự kiện", "Số đoạn"],
            [(event_labels.get(k, k), vi(n)) for k, n in l["events"].most_common()],
        )
    )
    checks = a["checks"]
    add(
        f"Số bản AI sai liên kết với bản sinh ban đầu là {checks['ai_source']}, thiếu đoạn người cùng tài liệu và tập là "
        f"{checks['unpaired_ai']}. Có {sum(checks['doc_overlap'].values())} lượt giao tài liệu giữa bốn tập độc lập, "
        f"{checks['unseen_overlap']} mô hình giao giữa nhóm đã thấy và Test, {checks['wrong_stress_file']} bản sửa nhẹ sai tập. "
        f"Đối chiếu mã đoạn người cuối với giai đoạn 2 cho {p['human_stage2_symmetric_difference']} mã khác nhau "
        f"và {p['human_wrong_document']} sai tài liệu khi truy ngược đến tệp hợp nhất."
    )
    add("### Đọc lại 15 cặp từ đúng trang PDF")
    add(
        "Trong từng tập, sắp mã đoạn người có cặp theo thứ tự tăng dần rồi chọn ngẫu nhiên năm đoạn không lặp và một bản AI cùng nguồn, "
        "dùng hạt giống 42. Chỉ số trang bắt đầu từ 0. Mỗi ô trích tối đa 300 ký tự. "
        "Dùng chuỗi từ khớp dài nhất làm mốc, sau đó dóng hai chuỗi trong cửa sổ rộng thêm 24 từ mỗi phía. "
        "Tỷ lệ khớp tính trên từ của đoạn gốc sau chuẩn hóa Unicode, chữ thường và bỏ dấu câu khi so. "
        "Từ lệch có thể do phông chữ, không đủ để kết luận mất nội dung."
    )
    add(
        "Cờ nghi đầu/chân trang khi chữ khớp nằm trong 6% biên trên hoặc dưới. Cờ thứ tự khi nhảy ngược quá 14% chiều cao trang hoặc "
        "bỏ qua ít nhất 12 từ PDF. Cờ đầu/cuối dựa vào hoa thường và dấu câu. Mỗi cờ chỉ gợi ý đọc lại."
    )
    flag_names = {
        "missing_vs_pdf": "có từ lệch",
        "header_footer": "nghi đầu/chân trang",
        "order_jump": "nghi đảo thứ tự",
        "broken_start": "kiểm tra đầu câu",
        "broken_end": "kiểm tra cuối câu",
        "stage1_trim": "đổi ở bước 1",
        "stage2_changed": "đổi ở bước 2",
        "human_trim": "rút đoạn người",
        "ai_trim": "rút bản AI",
    }
    for i, t in enumerate(a["traces"], 1):
        flags = ", ".join(flag_names[k] for k, v in t["flags"].items() if v) or "không có"
        pages = ", ".join(map(str, t["page_indices"]))
        add(
            f"#### {i:02d} · {DISPLAY[t['split']]} · \x60{t['document_id']}\x60 · trang {pages}\n\n"
            f"\x60{t['chunk_id']}\x60 · {t['tier']} · {t['model']}\n\n"
            f"Khớp {percent(t['matched_pct'])}, {t['unmatched_chunk_tokens']} từ gốc chưa khớp, "
            f"{t['extra_pdf_tokens_in_window']} từ PDF ngoài đối sánh. Cờ ghi nhận gồm {flags}."
        )
        add(
            table(
                ["PDF", "Đoạn gốc", "Người sau xử lý", "Người sau tách từ", "AI cùng nguồn"],
                [[t[k] for k in ("pdf", "raw", "text", "text_wseg", "ai")]],
            )
        )
        if t.get("differences"):
            add(
                "Vị trí cần đọc lại (PDF → đoạn gốc) — "
                + ", ".join(f"“{d['pdf'] or '∅'}” → “{d['raw'] or '∅'}”" for d in t["differences"][:4])
                + "."
            )
    return emit


def output_b(b, d):
    g = b["groups"]
    emit = []
    add = emit.append
    add("## B. Chữ, từ và chất lượng đoạn")
    add(
        "Mỗi dòng đếm trên toàn bộ nhóm ghi ở cột đầu. Nhóm người gộp có cả văn bản ngoài CNTT. "
        "Nhóm AI gộp có cả sửa nhẹ. Các dòng con có giao với dòng tổng, không cộng dồn."
    )
    add("### Vị trí dấu thanh")
    add(
        "Dùng đúng hai danh sách đối chiếu được yêu cầu, đếm theo tiếng trọn vẹn sau chuẩn hóa NFC và bỏ phân biệt hoa thường. "
        "Tỷ lệ cũ = số lượt cũ / (số lượt cũ + số lượt mới). Cột % đoạn cho biết tỷ lệ có ít nhất một lượt. "
        "Một đoạn có thể dùng cả hai kiểu. Tên ‘cũ’ và ‘mới’ là quy ước của phép đo, không phải phán quyết đúng sai."
    )

    def tone_row(k):
        x = g[k]
        return [
            DISPLAY.get(k, k),
            vi(x["n"]),
            vi(x["occurrences"]["old"]),
            percent(x["passage_pct"]["old"]),
            vi(x["occurrences"]["new"]),
            percent(x["passage_pct"]["new"]),
            percent(x["old_ratio"] * 100 if x["old_ratio"] is not None else None),
            percent(100 * x["old_strict_ratio"]),
        ]

    add(
        table(
            ["Nhóm", "N", "Lượt cũ", "% đoạn cũ", "Lượt mới", "% đoạn mới", "Tỷ lệ cũ", "Loại cặp mơ hồ"],
            [tone_row(k) for k in ["human", "ai", "main_human", "main_ai", OOD, *TIERS]],
        )
    )
    add(
        "Các cặp quỳ/quý và thuở/thủa có thể khác từ hoặc khác nghĩa. Cột cuối loại quỳ, qúy, quý, thuở, thủa. "
        "Không thay tự động những từ này. Tần suất từng dạng theo tập và theo kiểu can thiệp nằm trong tệp JSON."
    )
    pairs = list(zip(OLD[:13] + ["quỳ/qúy"] + OLD[15:], NEW, strict=True))

    def freq(k, word):
        return vi(sum(g[k]["tones"][w] for w in word.split("/")))

    add(
        table(
            ["Cũ", "Mới", "Người cũ", "Người mới", "AI cũ", "AI mới"],
            [[a, c, freq("human", a), freq("human", c), freq("ai", a), freq("ai", c)] for a, c in pairs],
        )
    )
    add("### Dấu vết trình bày, tự xưng và nhiễu ký tự")
    add(
        "Mỗi ô ghi số đoạn và tỷ lệ có ít nhất một lần xuất hiện. Tự chỉ gồm các cách xưng hô và từ chỉ công trình như "
        "“chúng em”, “tác giả”, “đồ án”, “luận văn”. Một tham chiếu tới hình/bảng vẫn có thể hợp lệ."
    )
    checks = {
        "vowelless": "Không có nguyên âm",
        "odd_cluster": "Cụm âm lạ hoặc dính tiếng",
        "non_latin": "Ký hiệu ngoài ASCII và Latin",
        "stray_mark": "Dấu rời",
        "private_use": "Ký tự vùng riêng",
        "math": "Toán tử",
        "code": "Dấu hiệu mã lệnh",
        "layout": "Hình, bảng, mục kèm số",
        "dangling": "Nghi tham chiếu hình/bảng rời",
        "self": "Tự chỉ",
        "any_punct": "Ít nhất một lỗi dấu nghi vấn",
        "repeat": "Câu lặp trong đoạn",
        "short": "Dưới 30 từ",
        "single": "Dưới 2 câu",
        "sentence_count_mismatch": "Đếm lại số câu khác dữ liệu",
    }

    def cell(k, key):
        return f"{vi(g[k]['passages'][key])} ({percent(g[k]['passage_pct'][key])})"

    add(
        table(
            ["Dấu hiệu", "Người", "AI gộp", "Người Test", "AI Test", "Toàn bộ"],
            [
                [label, *(cell(k, key) for k in ("human", "ai", "test/H", "test/AI", "all"))]
                for key, label in checks.items()
            ],
        )
    )
    add(
        "Bộ dò âm tiết bỏ qua từ viết hoa toàn bộ, ký hiệu một chữ và từ viết tắt CNTT phổ biến. Nó xét cụm phụ âm đầu/cuối "
        "của từ có dấu, hoặc từ không có nguyên âm. Tên riêng và từ mượn dễ bị đánh dấu nhầm. "
        "Mẫu mã lệnh bắt cả từ tiếng Anh như “from” nên cần đọc lại trước khi loại."
    )
    for key, title in [
        ("vowelless", "Không nguyên âm"),
        ("odd_cluster", "Cụm âm lạ"),
        ("non_latin", "Ký hiệu"),
        ("code", "Dấu hiệu mã lệnh"),
    ]:
        hits = b["examples"].get(key, [])[:8]
        add(
            f"**{title}** — "
            + (", ".join(f"“{protect(w)}” ({vi(n)})" for w, n in hits) or "không phát hiện")
            + "."
        )
    add(
        "Dòng chữ ASCII đếm từ chỉ gồm chữ cái ASCII trên tổng từ chữ cái. Cột tiếng Anh chỉ dùng một danh sách ngắn từ Anh thông dụng và "
        "thuật ngữ CNTT, có thể nhầm tiếng Việt không dấu. Hai cột cuối tính lượt trên 100 ký tự, nhóm toán tử gồm =, +, ≤ viết là <=, ≥ viết là >= và %."
    )
    keys = ["all", "human", "ai", *TIERS, OOD]
    add(
        table(
            ["Nhóm", "Từ ASCII", "Ước lượng từ Anh", "Chữ số", "Toán tử"],
            [
                [
                    DISPLAY[k],
                    *(
                        percent(g[k]["ratios_pct"][x])
                        for x in ("ascii_alpha", "english_proxy", "digits", "math")
                    ),
                ]
                for k in keys
            ],
        )
    )
    add(
        "Dấu nháy được kiểm tra theo số dấu nháy kép lẻ, ngoặc tròn xét cả thứ tự đóng và mở. Dấu câu rời có thể thuộc ký hiệu kỹ thuật."
    )
    names = [
        "Ngoặc tròn rỗng",
        "Ngoặc vuông rỗng",
        "Phẩy rồi chấm",
        "Nhiều chấm",
        "Hai chấm phẩy",
        "Hai dấu phẩy",
        "Hai chấm rồi chấm",
        "Đầu đoạn lạ",
        "Cuối đoạn lạ",
        "Nháy kép lẻ",
        "Ngoặc tròn lệch",
    ]
    add(
        table(
            ["Dấu nghi vấn", "Người", "AI", "Tổng"],
            [
                [label, *(vi(g[k]["passages"][key]) for k in ["human", "ai", "all"])]
                for key, label in zip([*PUNCT, "quote", "parenthesis"], names, strict=True)
            ],
        )
    )
    ex = b["exceptions"]
    add(
        f"Đếm lại có {ex['observed']} đoạn dưới hai câu, nhật ký có {ex['ledger']} mã, giao đúng {ex['intersection']} mã. "
        f"Chỉ có trong dữ liệu {len(ex['observed_only'])} mã, chỉ có trong nhật ký {len(ex['ledger_only'])} mã. "
        f"Trong nhóm dưới 30 từ, {ex['short_and_logged']} mã thuộc nhật ký ngoại lệ. Câu lặp được xét sau khi tách lại câu, "
        "đưa về NFC, chữ thường và khoảng trắng đơn."
    )
    add("### Trùng nội dung và nguy cơ rò rỉ")
    add(
        "Trùng hoàn toàn dùng NFC, gộp khoảng trắng và không phân biệt hoa thường, giữ dấu câu. "
        "Gần trùng dùng tập các chuỗi 5 từ liên tiếp sau khi bỏ dấu câu. Jaccard là kích thước giao chia kích thước hợp, "
        "ngưỡng từ 0,80 gồm cả trùng tuyệt đối. So khớp tiền tố có chặn theo độ dài rồi kiểm lại bằng tập từ thật, không lấy mẫu. "
        "Bảng đếm cặp không thứ tự. Cùng tập và khác tập trong bảng là theo tệp xuất."
    )
    exact, near = d["exact"], d["jaccard_ge_0.8"]
    add(
        table(
            ["Tệp thứ nhất", "Tệp thứ hai", "Trùng", "Jaccard ≥ 0,80"],
            [
                [*(DISPLAY[f] for f in k.split("|")), vi(n), vi(near["by_file"][k])]
                for k, n in exact["by_file"].items()
            ],
        )
    )
    add(
        f"Trong bốn tệp độc lập (Train, Dev, Test và ngoài CNTT), {vi(exact['core_pairs'])} cặp trùng và "
        f"{vi(near['core_pairs'])} cặp đạt ngưỡng, trong đó {near['core_cross']} cặp giữa các tập. "
        f"Khi thêm sửa nhẹ, có {vi(exact['n'])} cặp trùng và {vi(near['n'])} cặp đạt ngưỡng, {vi(near['same_source'])} cặp cùng nguồn. "
        f"Tính theo nhãn tập gốc của sửa nhẹ, còn {near['cross_source_split']} cặp vượt ranh giới tập."
    )
    add(
        table(
            ["Loại cặp", "Trùng", "Jaccard ≥ 0,80"],
            [
                [k.replace("|", " ↔ "), vi(exact["type_pairs"][k]), vi(v)]
                for k, v in near["type_pairs"].most_common()
            ],
        )
    )
    add(
        "Trùng nhãn người và AI trong cùng nguồn có thể làm giảm ý nghĩa của phép đo sửa nhẹ. Các mã cặp, loại can thiệp và điểm Jaccard nằm trong JSON."
    )
    add("### Tách từ và nguy cơ bị cắt ở 256 đơn vị")
    add(
        "Đếm theo khoảng trắng trước và sau PyVi. Tỷ lệ ghép là số đơn vị chứa gạch dưới trên số đơn vị sau tách. "
        "PyVi tách cả dấu câu nên số đơn vị sau tách không chỉ phản ánh số từ ghép."
    )
    add(
        table(
            [
                "Nhóm",
                "Trước/đoạn",
                "Sau/đoạn",
                "Sau/trước",
                "Tỷ lệ ghép",
                "Dấu đứng riêng",
                "Nghi ghép từ Anh/mã",
                "Dính dấu/gạch dưới",
            ],
            [
                [
                    DISPLAY[k],
                    vi(g[k]["occurrences"]["word_count"] / g[k]["n"], 2),
                    vi(g[k]["occurrences"]["wseg_count"] / g[k]["n"], 2),
                    percent(g[k]["ratios_pct"]["wseg_count"]),
                    percent(g[k]["ratios_pct"]["joined_tokens"]),
                    *(cell(k, x) for x in ("seg_space", "seg_english", "seg_glue")),
                ]
                for k in keys
            ],
        )
    )
    add(
        "Ví dụ nghi ghép từ Anh hoặc mã gồm "
        + (
            ", ".join(
                f"\x60{protect(w)}\x60 ({vi(n)})" for w, n in b["examples"].get("seg_english", [])[:10]
            )
            or "không phát hiện"
        )
        + "."
    )
    add(
        "**15 cụm kỹ thuật có nhiều lượt bị tách nhất** — So với một danh sách cụm CNTT định trước. "
        "Một thuật ngữ nhiều từ có thể tách thành các từ hợp lệ. Đây là danh sách cần xem lại, không phải 15 lỗi đã xác nhận."
    )
    add(
        table(
            ["Cụm đối chiếu", "Cách tách phổ biến", "Lượt tách", "Tổng gặp", "Tỷ lệ"],
            [
                [
                    m["term"],
                    f"\x60{m['example']}\x60",
                    vi(m["split"]),
                    vi(m["total"]),
                    percent(m["split"], m["total"]),
                ]
                for m in b["compounds"][:15]
            ],
        )
    )
    for model, meta in b["token_lengths"].items():
        add(f"**{model}** · \x60{meta['field']}\x60 · **{meta['method']}**")
        if meta["reason"]:
            add(
                f"{meta['reason']} Ước lượng bằng cách tách dấu câu, chia mỗi chuỗi chữ/số/gạch dưới thành nhóm tối đa 7 ký tự rồi cộng 2 đơn vị đặc biệt. "
                "Cột 5 và 9 thay đổi giả định độ dài, không phải khoảng tin cậy. Không dùng số này làm tỷ lệ cắt thực của mô hình."
            )
        add(
            table(
                ["Tập", "N", "Trên 256", "Tỷ lệ", "Giả định 5", "Giả định 9"],
                [
                    [
                        DISPLAY[k],
                        vi(m["n"]),
                        vi(m["gt256"]),
                        percent(m["pct"]),
                        *(percent(m.get("sensitivity_pct", {}).get(w)) for w in ("5", "9")),
                    ]
                    for k, m in meta["groups"].items()
                    if k in ["all", *FILES, "human", "ai"]
                ],
            )
        )
    return emit


def summarize_funnel(a):
    p, f, s = a["pdf"], a["stage1"], a["stage2"]
    a["tier_totals"] = {t: sum(x["tiers"][t] for x in a["ai_source"].values()) for t in TIERS}
    n_ai = sum(a["tier_totals"].values())
    n_h = sum(s["kept_chunks"].values())
    n_cs = n_h - s["kept_chunks"]["ood"]
    n_all = n_ai + n_h
    table = []

    def add(stage, unit, base, count):
        table.append(
            {"stage": stage, "unit": unit, "input": base, "count": count, "pct": pct(count, base)}
        )

    add("Từ mô tả đến kho hiện tại", "PDF", p["upstream_documented"], p["pdf_disk"])
    add("Có ít nhất một đoạn", "PDF", p["pdf_disk"], p["chunk_docs"])
    add("Có cờ ready ở tệp hợp nhất", "Đoạn", p["chunks_all"], p["ready"])
    add("Đưa vào bộ chia ban đầu", "Đoạn", p["chunks_all"], p["splits_rows"])
    for label, field in [
        ("Giai đoạn 1 giữ", "total_clean_chunks"),
        ("Giai đoạn 1 chỉnh phần dẫn", "trimmed_trailing_colon_chunks"),
        ("Giai đoạn 1 cách ly", "quarantined_chunks"),
    ]:
        add(label, "Đoạn", f["total_input_chunks"], f[field])
    for label, n in [
        ("Giai đoạn 2 giữ CNTT", n_cs),
        ("Tách ngoài CNTT", n_h - n_cs),
        ("Giai đoạn 2 loại", s["removed_chunks"]),
    ]:
        add(label, "Đoạn", sum(s["input_chunks"].values()), n)
    add("Đưa AI vào bộ chính", "Bản AI", n_ai, n_ai - a["tier_totals"]["p_light"])
    add("Đưa AI vào thử thách", "Bản AI", n_ai, a["tier_totals"]["p_light"])
    for name in FILES:
        if name in SPLITS:
            expected = s["kept_chunks"][name] + sum(a["ai_source"][name]["tiers"][t] for t in TIERS[:-1])
        else:
            expected = a["tier_totals"]["p_light"] if name == STRESS else n_h - n_cs
        add("Sau xử lý · " + DISPLAY[name], "Đoạn", expected, a["final"][name]["total"])
    add("Tổng sau xử lý", "Đoạn", n_all, sum(x["total"] for x in a["final"].values()))
    a["retention"] = table
    a["funnel_table"] = [
        [r["stage"], r["unit"], vi(r["input"]), vi(r["count"]), percent(r["pct"])] for r in table
    ]


def audit():
    print("A: PDF verification and source joins", flush=True)
    data = load_final()
    a, events = funnel(data)
    summarize_funnel(a)
    print("B: exhaustive Jaccard join", flush=True)
    dup = deduplicate(data)
    gc.collect()
    print("B: orthography, integrity and segmentation", flush=True)
    b = scan(data, events)
    print("C: label and generator contrasts", flush=True)
    c = structure(data)
    l = lexical(data)
    return {
        "runtime": {
            "interpreter": Path(sys.executable).name,
            "python": sys.version.split()[0],
            "pymupdf": a["pdf_engine"],
            "seed": 42,
            "offline": True,
        },
        "lineage": a,
        "quality": b,
        "duplicates": dup,
        "structure": c,
        "lexical": l,
    }


def output_c(struct, lex):
    emit = []
    add = emit.append
    add("## C. Dấu hiệu phân biệt người và AI")
    add("### Độ dài theo nguồn sinh")
    add(
        "So với tất cả đoạn người trong cùng tập. Mỗi dòng mô hình chỉ gồm ba loại AI chính. "
        "Sửa nhẹ được tính riêng theo tập gốc. P10, P50 và P90 lần lượt là các mốc 10%, 50% và 90% số từ. "
        "Từ/câu = tổng số từ chia tổng số câu. AUROC ở đây dùng duy nhất số từ, điểm cao hơn dự báo AI. "
        "Mốc 0,50 tương ứng với xếp hạng ngẫu nhiên."
    )
    for s, block in struct.items():
        add("#### " + DISPLAY[s] + (" · mô hình chưa thấy" if s == "test" else " · mô hình đã thấy"))
        add(
            table(
                ["Nguồn", "N", "P10", "P50", "P90", "TB từ", "Max", "TB câu", "Từ/câu", "AUROC"],
                [
                    [
                        DISPLAY.get(k, k),
                        vi(m["n"]),
                        *(vi(m[key], 1) for key in ("p10", "p50", "p90", "mean")),
                        m["max"],
                        vi(m["sentence_mean"], 2),
                        vi(m["avg_words_per_sentence"], 2),
                        vi(m["length_auroc"], 4),
                    ]
                    for k, m in block["distributions"].items()
                ],
            )
        )
    test = struct["test"]["distributions"]
    weighted = sum(test[k]["length_auroc"] * test[k]["n"] for k in TIERS[:3]) / test["main_ai"]["n"]
    g = test["g_independent"]
    model_order = sorted([k for k in test if k not in DISPLAY], key=lambda k: -test[k]["length_auroc"])
    add(
        f"**Vì sao Test vẫn đạt {vi(weighted, 4)}?** Cùng đối chiếu với {vi(test['human']['n'])} đoạn người, "
        "AUROC chung chính là trung bình AUROC theo loại, có trọng số bằng số đoạn AI từng loại. "
        f"Người viết trung bình {vi(test['human']['mean'], 2)} từ. Bản viết độc lập trung bình {vi(g['mean'], 2)} từ, "
        f"chiếm {percent(g['n'], test['main_ai']['n'])} AI và đóng góp {vi(g['excess_contribution'], 4)} trong "
        f"{vi(weighted - 0.5, 4)} điểm vượt 0,50. Sửa nhiều đóng góp {vi(test['p_heavy']['excess_contribution'], 4)}, "
        f"sửa vừa {vi(test['p_medium']['excess_contribution'], 4)}. Ngưỡng 208 chỉ xử lý đuôi dài, không cân bằng vùng giữa hai phân bố."
    )
    add(
        "Hai nguồn dễ nhận bằng độ dài nhất là "
        + ", ".join(f"{k} ({vi(test[k]['length_auroc'], 4)})" for k in model_order[:2])
        + f". Đầu kia là {model_order[-1]} ({vi(test[model_order[-1]]['length_auroc'], 4)}). "
        "Không thể áp kết luận về độ dài của một mô hình cho cả chín nguồn."
    )
    add("### Thử dùng một dấu hiệu duy nhất")
    add(
        "Cột ‘có’ cho điểm 1 nếu đoạn có ít nhất một lần xuất hiện, cột ‘vắng’ đảo chiều. "
        "AI là nhãn dương. Chọn chiều tốt hơn ngay trên Test chỉ phục vụ mô tả, không phải một bộ phân loại đã kiểm định."
    )
    names = {
        "old": "Dấu cũ",
        "old_strict": "Dấu cũ, loại từ mơ hồ",
        "self": "Tự chỉ",
        "layout": "Tham chiếu bố cục",
    }
    add(
        table(
            ["Tập", "Dấu hiệu", "% đoạn người", "% đoạn AI", "AUROC có", "AUROC vắng", "Chiều tốt hơn"],
            [
                [
                    DISPLAY[s],
                    names[k],
                    percent(m["human_pct"]),
                    percent(m["ai_pct"]),
                    *(vi(m[q], 4) for q in ("presence_auroc", "absence_auroc", "best_direction_auroc")),
                ]
                for s in ("train", "test")
                for k, m in struct[s]["single_cues"].items()
            ],
        )
    )
    add("### Tách khuôn mở đoạn khỏi văn phong")
    add(
        "Đếm không phân biệt hoa thường. Hai dòng đầu mỗi tập yêu cầu cụm nằm ngay đầu đoạn. "
        "Ba dòng còn lại xét ở mọi vị trí. Cụm dài nêu tên ngành xuất hiện tập trung ở AI đã thấy, "
        "có thể phản ánh cách đặt yêu cầu sinh. Cần đối chiếu mẫu yêu cầu trước khi quy nguyên nhân."
    )
    add(
        table(
            ["Tập", "Từ/cụm", "Người", "AI", "AUROC có"],
            [
                [
                    DISPLAY[s],
                    k,
                    percent(v["human"], m["distributions"]["human"]["n"]),
                    percent(v["ai"], m["distributions"]["main_ai"]["n"]),
                    vi(v["auroc"], 4),
                ]
                for s, m in struct.items()
                for k, v in m["openings"].items()
            ],
        )
    )
    add("### Hồi quy logistic chẩn đoán")
    lr = lex["logistic"]
    add(
        f"Chỉ học từ {vi(lr['n_fit'])} đoạn Train, giữ hoa thường. Ghép TF-IDF từ đơn/cặp từ và chuỗi 3–5 ký tự "
        f"trong biên từ, tổng {vi(lr['n_features'])} đặc trưng. Hồi quy logistic cân bằng trọng số lớp, ngưỡng điểm 0. "
        "Không học lại từ Test. Bảng gộp dùng toàn bộ đoạn một lần. Bảng theo nguồn tính riêng từng mô hình với cùng tập người rồi "
        "lấy trung bình đều. Chênh lệch giữa hai cách có thể do tỷ lệ lớp."
    )
    add(
        table(
            ["Tập", "Cách tính", "Macro-F1", "Độ chính xác", "AUROC", "Đúng ở người"],
            [
                [
                    DISPLAY[s],
                    label,
                    *(
                        vi(lr[s][method][key], 4)
                        for key in ("macro_f1", "accuracy", "auroc", "human_accuracy")
                    ),
                ]
                for method, label in (("pooled", "Gộp"), ("generator_mean", "Đều theo nguồn"))
                for s in ("dev", "test")
            ],
        )
    )
    pooled = lr["dev"]["pooled"]["macro_f1"] - lr["test"]["pooled"]["macro_f1"]
    macro = lr["dev"]["generator_mean"]["macro_f1"] - lr["test"]["generator_mean"]["macro_f1"]
    add(
        f"Chênh lệch Macro-F1 (Dev trừ Test) là {vi(pooled, 4)} khi gộp và {vi(macro, 4)} khi tính đều theo nguồn. "
        "Nếu hai cách cho dấu trái nhau thì không có cơ sở kết luận mô hình luôn suy giảm khi gặp nguồn mới. "
        "Đây là phép chẩn đoán riêng, không thay cho kết quả của các bộ phát hiện chính."
    )
    add(
        "**Cách đọc nhãn ở các bảng từ vựng.** Dấu, tự chỉ, bố cục/số, dấu câu, miền và khuôn mở đoạn là các nhóm "
        "cần kiểm tra vì có thể phản ánh cách tạo dữ liệu. Văn phong gồm từ nối, từ tình thái và danh hóa có thể giữ lại. "
        "Mảnh chữ hoặc ngữ cảnh là trường hợp chưa đủ căn cứ. Các nhãn do quy tắc gợi ý, không chứng minh quan hệ nhân quả."
    )
    add(
        "Ví dụ, “thì”, “sẽ”, “chúng ta” nghiêng về người, còn “đồng thời”, “nhằm”, “qua đó”, “đóng vai” phản ánh cách diễn đạt. "
        "Không nên xóa từ nối. Cụm “nghệ Thông”, “và Công” có thể chỉ là mảnh của tên ngành và “H T”, “T ERP” cần kiểm tra "
        "nguồn tài liệu hoặc lỗi tách chữ. Với mảnh ký tự, ký hiệu ␠ biểu thị khoảng trắng."
    )

    def coef(v):
        return [
            v["term"].replace(" ", "␠") if v["kind"] == "char" else v["term"],
            "ký tự" if v["kind"] == "char" else "từ",
            v["cue"],
            vi(v["coef"], 4),
        ]

    add(
        table(
            ["Hạng", "Người", "Loại", "Nhóm", "Hệ số âm", "AI", "Loại", "Nhóm", "Hệ số dương"],
            [
                [i, *coef(h), *coef(a)]
                for i, (h, a) in enumerate(zip(lr["human"], lr["ai"], strict=True), 1)
            ],
        )
    )
    add("### 40 đặc trưng nghiêng về mỗi phía theo Monroe")
    add(
        "Đếm từ đơn và cặp từ có mặt trong ít nhất 10 đoạn của chính tập đang xét. Dùng tần suất gộp của các đặc trưng đạt ngưỡng "
        "để chia 1.000 lượt giả định theo tiên nghiệm Dirichlet. Với mỗi lớp, tính log của tỷ số số lượt đã làm trơn của đặc trưng "
        "so với phần còn lại. Lấy hiệu AI trừ người, chia cho căn bậc hai của tổng nghịch đảo hai số lượt đã làm trơn để được z. "
        "z âm nghiêng về người, z dương nghiêng về AI. Phần trăm là tỷ lệ đoạn có chứa, không phải tỷ lệ lượt từ. "
        "JSON lưu cả số đếm, z, chênh log và bảng riêng từng bậc từ. Việc khảo sát Test chỉ để mô tả, không dùng để chọn đặc trưng huấn luyện."
    )

    def item(r):
        return [r["term"], r["cue"], vi(r["z"], 2), percent(r["human_pct"]), percent(r["ai_pct"])]

    for s in ("train", "test"):
        for mode in ("cased", "uncased"):
            m = lex[s][mode]
            add(
                "#### "
                + DISPLAY[s]
                + " · "
                + ("giữ chữ hoa" if mode == "cased" else "không phân biệt hoa thường")
            )
            add(
                table(
                    [
                        "#",
                        "Nghiêng người",
                        "Nhóm",
                        "z",
                        "% người",
                        "% AI",
                        "Nghiêng AI",
                        "Nhóm",
                        "z",
                        "% người",
                        "% AI",
                    ],
                    [
                        [i, *item(h), *item(a)]
                        for i, (h, a) in enumerate(zip(m["human"], m["ai"], strict=True), 1)
                    ],
                )
            )
    return emit


def render(result):
    a, b, d, c, l = (result[k] for k in ("lineage", "quality", "duplicates", "structure", "lexical"))
    h, ai = b["groups"]["human"], b["groups"]["ai"]
    pct_old = percent(100 * h["old_ratio"]) + " ở người và " + percent(100 * ai["old_ratio"]) + " ở AI"
    old_cue = vi(c["test"]["single_cues"]["old"]["absence_auroc"], 4)
    near = d["jaccard_ge_0.8"]
    light = d["exact"]["type_pairs"]["human|p_light"]
    all_rows = b["groups"]["all"]["n"]
    p = a["pdf"]
    weak = sum(t["matched_pct"] < 100 for t in a["traces"])
    n_open = c["train"]["openings"]["Trong"]
    train = c["train"]["distributions"]
    au = c["test"]["distributions"]["main_ai"]["length_auroc"]
    out = [
        "# Kiểm toán dữ liệu từ PDF đến bộ phân loại người và AI",
        (
            f"**Phạm vi** — {vi(p['pdf_disk'])} PDF, {vi(all_rows)} đoạn cuối, "
            "14 mô hình sinh. Train dùng để học, Dev để đánh giá trên 5 nguồn đã thấy, Test để đánh giá trên 9 nguồn mới. "
            "Bản sửa nhẹ và văn bản ngoài CNTT là hai phép thử riêng."
        ),
        "## Kết quả cần thảo luận trước khi chạy GPU",
        (
            f"- Có **{near['core_cross']} cặp gần trùng giữa bốn tập độc lập**. Trong 15 cặp truy vết, "
            f"{15 - weak} đoạn khớp toàn bộ từ theo thứ tự, {weak} đoạn có từ lệch. Không suy rộng tỷ lệ này cho cả kho.\n"
            f"- **Đầu đoạn và độ dài** là hai dấu hiệu đáng kiểm soát. Train có {percent(n_open['ai'], train['main_ai']['n'])} "
            f"đoạn AI mở đầu bằng “Trong”, so với {percent(n_open['human'], train['human']['n'])} ở người. "
            f"AUROC chỉ dùng độ dài trên Test đi từ {vi(a['history']['before'], 4)} xuống {vi(au, 4)}.\n"
            f"- Tỷ lệ dấu cũ trong các lượt đối chiếu là {pct_old}. Dùng riêng sự vắng mặt của dấu cũ trên Test cho AUROC "
            f"{old_cue}. Đây là tín hiệu phụ có thiên lệch theo nguồn.\n"
            f"- Có **{light} cặp người và sửa nhẹ trùng nguyên văn sau chuẩn hóa**. Cần tách riêng khi diễn giải khả năng phát hiện sửa nhẹ."
        ),
        (
            f"Đã chạy ngoại tuyến bằng Python {sys.version.split()[0]} ({Path(sys.executable).name}) và PyMuPDF {a['pdf_engine']}. "
            "Chỉ dùng mã 12 ký tự cho tài liệu. Không ghi tên tệp nguồn hay đường dẫn cá nhân. "
            "Tệp JSON đi kèm lưu số đếm chi tiết. Tất cả các tỷ lệ hiển thị đều được làm tròn."
        ),
    ]
    out += output_a(a) + output_b(b, d) + output_c(c, l)
    warn = "CẢNH BÁO"
    fix = "CẦN SỬA TRƯỚC KHI TRAIN GPU"
    ok = "PASS"
    verdict = [
        (
            "Định danh và số trang PDF",
            ok if p["pdf_disk"] == p["sha256_ok"] == p["pages_match"] else fix,
            f"{p['sha256_ok']}/{p['pdf_disk']} khớp mã tệp",
        ),
        ("Sổ đếm giai đoạn trích xuất", warn, "Số đoạn ở báo cáo cũ và tệp cơ sở khác nhau"),
        (
            "Nối nguồn người và bản AI",
            ok
            if not any(v for k, v in a["checks"].items() if k != "doc_overlap")
            and not p["human_wrong_document"]
            else fix,
            "Đối chiếu từng mã và tài liệu nguồn",
        ),
        ("Đọc lại mẫu PDF", warn if weak else ok, f"{weak}/15 mẫu có từ cần so lại"),
        (
            "Phân tách tập và nguồn sinh",
            ok
            if not (sum(a["checks"]["doc_overlap"].values()) or a["checks"]["unseen_overlap"])
            else fix,
            "Tài liệu và nhóm mô hình được kiểm tra riêng",
        ),
        (
            "Trùng giữa các tập",
            ok if near["cross_source_split"] == 0 else fix,
            f"{near['cross_source_split']} cặp vượt ngưỡng giữa tập gốc",
        ),
        (
            "Trùng trong tập và lặp câu",
            warn,
            f"{near['core_pairs']} cặp trong bốn tệp chính và ngoài CNTT",
        ),
        (
            "Sửa nhẹ và xung đột nhãn",
            warn if light else ok,
            f"{light} cặp trùng với người, không dùng huấn luyện",
        ),
        ("Từ ngắn, âm tiết, ký hiệu, mã lệnh", warn, "Cần xem ngữ cảnh kỹ thuật trước khi loại"),
        ("Chính tả và vị trí dấu", warn, pct_old),
        ("Tự chỉ và bố cục", warn, "Đánh giá bằng tỷ lệ và AUROC một dấu hiệu"),
        (
            "Ngoại lệ dưới hai câu",
            ok if not b["exceptions"]["ledger_only"] and not b["exceptions"]["observed_only"] else fix,
            f"{b['exceptions']['intersection']} mã giao với nhật ký",
        ),
        ("Dấu câu còn sót", warn, f"{b['groups']['all']['passages']['any_punct']} đoạn có dấu nghi vấn"),
        ("Tách từ PyVi", warn, "Có nhiều cách tách cùng một cụm kỹ thuật"),
        (
            "Giới hạn 256 đơn vị",
            warn if any(m["reason"] for m in b["token_lengths"].values()) else ok,
            "Kiểm tra lại bằng đúng bộ tách của mô hình trước khi diễn giải",
        ),
        ("Độ dài", warn, f"AUROC trên Test {vi(au, 4)}"),
        ("Khuôn mở đoạn và tên ngành", warn, "Có thay đổi lớn giữa nguồn đã thấy và nguồn mới"),
        ("Đối chiếu từ vựng và hồi quy", ok, "Hồi quy chỉ học trên Train. Khảo sát Test tách riêng"),
    ]
    result["verdict"] = verdict
    out.append("## Bảng Kết luận Tổng hợp")
    out.append(
        "PASS nghĩa là đạt phép kiểm nêu trong dòng. Cảnh báo yêu cầu phân tích độ nhạy hoặc xem mẫu. "
        "Mức cần sửa trước khi chạy GPU dành cho sai liên kết, rò rỉ giữa tập hoặc lỗi phá vỡ phép đo chính."
    )
    out.append(table(["Phép kiểm", "Kết luận", "Căn cứ"], verdict))
    out.append("## Danh sách Khuyến nghị Ưu tiên")
    recs = [
        (
            "**Kiểm tra khuôn sinh trước khi diễn giải điểm.** Giữ nguyên bộ gốc. Trên Dev, báo cáo riêng các đoạn có và không có khuôn mở đầu, "
            "thử che cùng một danh sách cụm tên ngành cho cả hai lớp. Không xóa hàng loạt từ “Trong” hoặc từ nối."
        ),
        (
            "**Kiểm tra độ dài theo từng nguồn.** Đối chiếu trong các khoảng 20 từ với cùng phân bố độ dài giữa người và AI. "
            "Công bố song song kết quả gốc và kết quả ghép theo độ dài. Không giảm tiếp ngưỡng 208 chỉ để ép AUROC về 0,50."
        ),
        (
            "**Tách xung đột nhãn khỏi phép thử sửa nhẹ.** Đánh dấu các cặp trùng nguyên văn, báo cáo độ nhạy trên toàn bộ Test sửa nhẹ "
            "và phần đã loại bản trùng. Khi ước lượng sai số, gom theo tài liệu hoặc đoạn nguồn thay vì coi các bản là độc lập."
        ),
        (
            "**Thử chuẩn hóa dấu có kiểm soát.** Dùng bảng ánh xạ đã duyệt, áp dụng đối xứng rồi tách lại từ trên bản thử nghiệm. "
            "Giữ nguyên quỳ/quý và thuở/thủa. Xem lại các câu lệch PDF, ngoặc chưa cân và mã lệnh trước khi quyết định sửa."
        ),
        (
            "**Đo bằng đúng bộ tách trước khi chạy dài.** Đếm cả hai đơn vị đặc biệt, lưu tỷ lệ vượt 256 theo lớp, nguồn và tập. "
            "Giữ cả hai cách tính điểm theo đoạn và theo mô hình. Chốt quy tắc trên Train/Dev và dành một tập độc lập để xác nhận "
            "nếu dùng phát hiện trên Test để thay đổi quy trình."
        ),
    ]
    result["recommendations"] = recs
    out.append("\n".join(f"{i}. {text}" for i, text in enumerate(recs, 1)))
    return "\n\n".join(out) + "\n"


def main():
    result = audit()
    markdown = render(result)
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    for content in (markdown, payload):
        if re.search(r"(?i)\.pdf\b|\b\d{4,}_-_|\b[a-z]:[\\/]", content):
            raise ValueError("Privacy check: output suppressed")
    SUMMARY.write_text(payload, encoding="utf-8")
    MARKDOWN.write_text(markdown, encoding="utf-8")
    print(
        "Verified PDF mappings:",
        result["lineage"]["pdf"]["sha256_ok"],
        "passages:",
        result["quality"]["groups"]["all"]["n"],
        "traces:",
        len(result["lineage"]["traces"]),
    )
    print("Reports written:", MARKDOWN.name, SUMMARY.name)


if __name__ == "__main__":
    main()
