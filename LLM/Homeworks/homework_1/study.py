from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import chromadb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "corpus.jsonl"
CACHE = ROOT / "data" / "cache"
FIG = ROOT / "figures"
RES = ROOT / "results"

MODEL_NAME = "intfloat/multilingual-e5-small"
CHUNK_SIZE = 200
OVERLAP = 40  # 20% от 200
K_LIST = (1, 3, 5, 10)
PRIMARY_K = 5
RRF_K = 60
CANDIDATES = 30
BPE_NAME = "gpt2"
WP_NAME = "bert-base-cased"

H1_QUESTIONS = [
    {
        "id": "ki67_var",
        "question": "In the Ki-67 reproducibility study, what problem is named for assessment of a mid-range labelling index?",
        "gold": "Ki-67-LI suffers from high inter- and intra-observer variability",
    },
    {
        "id": "db06",
        "question": "Which named trial excluded patients with HER2 IHC score 0, and which ongoing trial is mentioned in the same sentence?",
        "gold": "patients with HER2 IHC score 0 status, the results of the ongoing DB-06",
    },
    {
        "id": "cep17",
        "question": "What chromosome 17 finding is said to mislead HER2 FISH results?",
        "gold": "centromeric region (CEP17) has been proven responsible for misleading HER2 FISH",
    },
    {
        "id": "fish_2013",
        "question": "Which two HER2 methods were used together in the one-year series, and which guideline year is named with them?",
        "gold": "fluorescent in-situ hybridisation (FISH), using the modified 2013 ASCO/CAP",
    },
    {
        "id": "gco_2012",
        "question": "In the 2012 global statistics cited by the triple-negative review, about how many women were diagnosed with breast cancer and how many died?",
        "gold": "approximately 1.7 million women diagnosed with breast cancer, and 521,900",
    },
    {
        "id": "va_dia",
        "question": "How were the Ki-67 slides read in the visual-versus-digital study, and in what cell increments?",
        "gold": "stained for Ki-67 and then assessed by VA and DIA. Five 100-cell increments",
    },
    {
        "id": "ki67_1983",
        "question": "In which year was the mouse monoclonal Ki-67 antibody discovered?",
        "gold": "1983 discovery of a mouse monoclonal antibody—the Ki-67 antibody",
    },
    {
        "id": "tma_4046",
        "question": "How was survival after immunohistochemical subtype assignment checked, and how many breast cancers were in that independent series?",
        "gold": "disease-specific survival was investigated with an independent tissue microarray series of 4046",
    },
    {
        "id": "pdl1_four",
        "question": "How many PD-L1 immunohistochemistry assay systems does the assay review compare at the start?",
        "gold": "methodologies of the 4 PD-L1 immunohistochemistry assay systems",
    },
    {
        "id": "plex_nine",
        "question": "How many protein markers can the multiplex stain place on one tissue section together with a nuclear counterstain?",
        "gold": "9 or more markers) [4, 72, 3, 5, 29, 73], plus a nuclear counterstain, on a single tissue section",
    },
]

H3_QUESTIONS = [
    {
        "id": "hard_tdxd",
        "group": "hard",
        "question": "Which antibody-drug conjugate abbreviated T-DXd is named for HER2-low breast cancer?",
        "gold": "trastuzumab deruxtecan (T-DXd)",
    },
    {
        "id": "hard_1325",
        "group": "hard",
        "question": "What exact Ki67 index cut point of 13.25% separated luminal B from luminal A tumors?",
        "gold": "best Ki67 index cut point to distinguish luminal B from luminal A tumors was 13.25%",
    },
    {
        "id": "hard_allred",
        "group": "hard",
        "question": "Which previously unreported Allred patterns 3 + 0, 4 + 0, and 5 + 0 appeared only with quantitative ER scoring?",
        "gold": "unreported cases of 3 + 0, 4 + 0, and 5 + 0 Allred scores",
    },
    {
        "id": "hard_sp142",
        "group": "hard",
        "question": "Which company is listed with the PD-L1 antibody clone SP142?",
        "gold": "PD-L1 SP142 (Ventana/Roche)",
    },
    {
        "id": "hard_4b5",
        "group": "hard",
        "question": "What is the clone name 4B5 of the PATHWAY anti-HER-2/neu antibody, and which vendor produces it?",
        "gold": "PATHWAY anti-HER-2/neu (4B5), Ventana Medical Systems",
    },
    {
        "id": "easy_reread",
        "group": "easy",
        "question": "Does asking experts to judge the same proliferation stain a second time remove the disagreement between them?",
        "gold": "inter-observer agreement did not improve when the same slides were re-examined",
    },
    {
        "id": "easy_multi",
        "group": "easy",
        "question": "How can a laboratory look at several proteins together in one slice of tissue?",
        "gold": "simultaneous detection of multiple markers on a single tissue section",
    },
    {
        "id": "easy_survival",
        "group": "easy",
        "question": "Once an aggressive breast tumor has already spread, about how long do patients live according to the review that puts this survival a little over one year?",
        "gold": "median survival time after metastasis is only 13.3 months",
    },
    {
        "id": "easy_er",
        "group": "easy",
        "question": "Why might a stain for the estrogen receptor be wrong in roughly one laboratory out of five worldwide?",
        "gold": "Up to 20% of the results of immunohistochemical analysis of ER around the world can either be false positive",
    },
    {
        "id": "easy_image",
        "group": "easy",
        "question": "Which free image program is paired with a plugin that scores brown antibody staining?",
        "gold": "digital image analysis software, ImageJ, which creates a pixel-by-pixel",
    },
]


def normalize_ws(text: str) -> str:
    return " ".join(text.split())


def load_docs() -> list[dict]:
    docs = []
    for line in DATA.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        row["text"] = normalize_ws(row["text"])
        row["tokens"] = row["text"].split()
        docs.append(row)
    return docs


_BPE = None


def bpe_tokenizer():
    global _BPE
    if _BPE is None:
        _BPE = AutoTokenizer.from_pretrained(BPE_NAME)
        _BPE.model_max_length = 10**9
    return _BPE


def partition_offsets(offsets: list[tuple[int, int]], n_chars: int) -> list[tuple[int, int]]:
    if not offsets:
        return [(0, n_chars)] if n_chars else []
    ends = []
    cursor = 0
    for _, stop in offsets:
        cursor = max(cursor, int(stop))
        ends.append(cursor)
    if ends[-1] < n_chars:
        ends[-1] = n_chars
    starts = [0]
    for end in ends[:-1]:
        starts.append(end)
    return list(zip(starts, ends))


def ensure_offsets(doc: dict) -> list[tuple[int, int]]:
    if "offsets" not in doc:
        mapping = bpe_tokenizer()(
            doc["text"],
            add_special_tokens=False,
            return_offsets_mapping=True,
        )["offset_mapping"]
        raw = [(int(start), int(stop)) for start, stop in mapping]
        doc["offsets"] = partition_offsets(raw, len(doc["text"]))
    return doc["offsets"]


def fixed_chunks(text: str, offsets: list[tuple[int, int]], size: int, overlap: int) -> list[str]:
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap должен быть от 0 до size-1")
    if not offsets:
        return [text] if text else []
    step = size - overlap
    chunks = []
    start = 0
    n = len(offsets)
    while start < n:
        stop = min(start + size, n)
        char_start = offsets[start][0]
        char_stop = offsets[stop - 1][1]
        piece = text[char_start:char_stop]
        if piece:
            chunks.append(piece)
        if stop >= n:
            break
        start += step
    return chunks


def build_fixed_corpus(docs: list[dict], overlap: int) -> list[dict]:
    rows = []
    for doc in docs:
        offsets = ensure_offsets(doc)
        parts = fixed_chunks(doc["text"], offsets, CHUNK_SIZE, overlap)
        for i, text in enumerate(parts):
            rows.append(
                {
                    "id": f"{doc['pmcid']}_{i}",
                    "pmcid": doc["pmcid"],
                    "title": doc["title"],
                    "chunk_index": i,
                    "text": text,
                }
            )
    return rows


ABBREV = ("Fig.", "Figs.", "Dr.", "et al.", "i.e.", "e.g.", "vs.", "No.", "St.", "approx.")


def split_sentences(text: str) -> list[str]:
    protected = text
    for abbr in ABBREV:
        protected = protected.replace(abbr, abbr.replace(".", "∯"))
    parts = re.split(r"(?<=[.!?])\s+", protected)
    sentences = []
    for part in parts:
        sentence = part.replace("∯", ".").strip()
        if len(sentence.split()) >= 4:
            sentences.append(sentence)
    return sentences


def semantic_chunks_from_sentences(sentences: list[str], embeddings: np.ndarray) -> tuple[list[str], np.ndarray, float]:
    if len(sentences) <= 1:
        return [" ".join(sentences)], np.array([]), float("nan")
    sims = np.sum(embeddings[:-1] * embeddings[1:], axis=1)
    threshold = float(np.percentile(sims, 25))
    groups: list[list[str]] = [[sentences[0]]]
    for sentence, sim in zip(sentences[1:], sims):
        if sim < threshold:
            groups.append([sentence])
        else:
            groups[-1].append(sentence)
    chunks = [" ".join(group) for group in groups]
    return chunks, sims, threshold


def relevant_ids(chunks: list[dict], gold: str) -> list[str]:
    return [row["id"] for row in chunks if gold in row["text"]]


def first_rank(ranked_ids: list[str], gold_ids: set[str]):
    for index, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in gold_ids:
            return index
    return ""


def hit_at_k(ranked_ids: list[str], gold_ids: set[str], k: int) -> float:
    if not gold_ids:
        return 0.0
    return float(any(doc_id in gold_ids for doc_id in ranked_ids[:k]))


def mean_hit(questions, ranked_by_qid, gold_by_qid, k: int) -> float:
    scores = [hit_at_k(ranked_by_qid[q["id"]], gold_by_qid[q["id"]], k) for q in questions]
    return float(np.mean(scores)) if scores else 0.0


def digest(texts: list[str], prefix: str) -> str:
    payload = MODEL_NAME + "\n" + prefix + "\n" + "\n".join(texts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class Encoder:
    def __init__(self):
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = SentenceTransformer(MODEL_NAME, device=device)
        self.device = device

    def encode(self, texts: list[str], prefix: str, cache_name: str) -> np.ndarray:
        CACHE.mkdir(parents=True, exist_ok=True)
        path = CACHE / f"{cache_name}.npy"
        key = CACHE / f"{cache_name}.sha"
        signature = digest(texts, prefix)
        if path.exists() and key.exists() and key.read_text() == signature:
            return np.load(path)
        payload = [f"{prefix}{text}" for text in texts]
        vectors = self.model.encode(
            payload,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        vectors = np.asarray(vectors, dtype=np.float32)
        np.save(path, vectors)
        key.write_text(signature)
        return vectors

    def query(self, text: str) -> np.ndarray:
        vector = self.model.encode(
            f"query: {text}",
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vector, dtype=np.float32)


def store_collection(name: str, chunks: list[dict], embeddings: np.ndarray) -> chromadb.Collection:
    client = chromadb.PersistentClient(path=str(ROOT / "data" / "chroma"))
    try:
        client.delete_collection(name)
    except Exception:
        pass
    collection = client.create_collection(name=name, metadata={"hnsw:space": "cosine"})
    batch = 256
    for start in range(0, len(chunks), batch):
        stop = start + batch
        collection.add(
            ids=[row["id"] for row in chunks[start:stop]],
            documents=[row["text"] for row in chunks[start:stop]],
            embeddings=embeddings[start:stop].tolist(),
            metadatas=[
                {"pmcid": row["pmcid"], "title": row["title"][:180], "chunk_index": row["chunk_index"]}
                for row in chunks[start:stop]
            ],
        )
    return collection


def dense_search(collection: chromadb.Collection, vector: np.ndarray, n: int) -> list[str]:
    found = collection.query(query_embeddings=[vector.tolist()], n_results=n)
    return found["ids"][0]


BM25_RE = re.compile(r"[a-z0-9]+(?:[-+][a-z0-9]+)*")


def bm25_tokens(text: str) -> list[str]:
    return BM25_RE.findall(text.lower())


def bm25_search(index: BM25Okapi, chunks: list[dict], query: str, n: int) -> list[str]:
    scores = index.get_scores(bm25_tokens(query))
    order = np.argsort(scores)[::-1][:n]
    return [chunks[int(i)]["id"] for i in order]


def rrf_fuse(dense_ids: list[str], sparse_ids: list[str], k: int = RRF_K) -> list[str]:
    scores: dict[str, float] = defaultdict(float)
    for rank, doc_id in enumerate(dense_ids, start=1):
        scores[doc_id] += 1.0 / (k + rank)
    for rank, doc_id in enumerate(sparse_ids, start=1):
        scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


def recalls(questions, ranked, gold) -> dict:
    return {f"recall@{k}": round(mean_hit(questions, ranked, gold, k), 3) for k in K_LIST}


def assert_golds(corpus_text: str, questions: list[dict]) -> None:
    missing = [q["id"] for q in questions if q["gold"] not in corpus_text]
    if missing:
        raise SystemExit(f"Gold-фразы не найдены в корпусе: {missing}")


def token_span(text: str, offsets: list[tuple[int, int]], start: int, stop: int) -> str:
    return text[offsets[start][0] : offsets[stop - 1][1]]


def span_hits(docs: list[dict], left: int, right: int) -> tuple[int, int, int]:
    total = n_plain = n_over = 0
    for doc in docs:
        offsets = ensure_offsets(doc)
        text = doc["text"]
        plain = fixed_chunks(text, offsets, CHUNK_SIZE, 0)
        overlapped = fixed_chunks(text, offsets, CHUNK_SIZE, OVERLAP)
        cut = CHUNK_SIZE
        while cut + right < len(offsets) and cut - left >= 0:
            span = token_span(text, offsets, cut - left, cut + right)
            total += 1
            n_plain += int(any(span in chunk for chunk in plain))
            n_over += int(any(span in chunk for chunk in overlapped))
            cut += CHUNK_SIZE
    return total, n_plain, n_over


def coverage_by_width(docs: list[dict], widths=(20, 40, 80)) -> pd.DataFrame:
    rows = []
    for width in widths:
        total, n_plain, n_over = span_hits(docs, width // 2, width - width // 2)
        rows.append(
            {
                "span_tokens": width,
                "n_boundaries": total,
                "contained_no_overlap": round(n_plain / total, 3),
                "contained_overlap": round(n_over / total, 3),
            }
        )
    return pd.DataFrame(rows)


INK = "#1C1917"
GRID = "#E7E5E4"
PLAIN = "#A8A29E"
OVER = "#0F766E"
SEM = "#C2410C"
DENSE = "#1E3A5F"
BM25 = "#B45309"
HYBRID = "#0F766E"
WP = "#6D28D9"

H1_LABELS = {
    "ki67_var": "разброс Ki-67",
    "db06": "DB-06",
    "cep17": "CEP17",
    "fish_2013": "FISH, 2013",
    "gco_2012": "статистика 2012",
    "va_dia": "VA/DIA",
    "ki67_1983": "Ki-67, 1983",
    "tma_4046": "серия 4046",
    "pdl1_four": "4 системы PD-L1",
    "plex_nine": "9 маркеров",
}
H3_LABELS = {
    "hard_tdxd": "T-DXd",
    "hard_1325": "Ki-67 13.25%",
    "hard_allred": "Allred 3+0",
    "hard_sp142": "SP142",
    "hard_4b5": "4B5",
    "easy_reread": "повторная оценка",
    "easy_multi": "несколько белков",
    "easy_survival": "13.3 месяца",
    "easy_er": "ошибка ER",
    "easy_image": "ImageJ",
}
RECALL_LABELS = {
    "fixed, без overlap": "без overlap",
    "fixed, overlap 20%": "overlap 20%",
    "semantic": "semantic",
    "исходный текст": "исходный текст",
    "после BPE round-trip": "BPE round-trip",
    "после WordPiece round-trip": "WordPiece",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "PT Sans",
            "font.size": 9,
            "axes.unicode_minus": False,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": "#44403C",
            "ytick.color": "#44403C",
            "axes.edgecolor": "#D6D3D1",
        }
    )


def _finish(ax, title: str, xlabel: str, ylabel: str, grid: str = "y") -> None:
    ax.set_title(title, loc="left", color=INK, pad=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.7, zorder=0)
        ax.set_axisbelow(True)


def _legend(ax, **kwargs) -> None:
    ax.legend(frameon=False, loc=kwargs.pop("loc", "upper left"), **kwargs)


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def _share(value: float) -> str:
    if value >= 0.995:
        return "1"
    if value >= 0.1:
        return f"{value:.2f}"
    return f"{value:.3f}".rstrip("0").rstrip(".")


def _recall_line(ax, frame: pd.DataFrame, colors: dict[str, str], dodge: float = 0.0) -> None:
    ks = np.array(K_LIST, dtype=float)
    n = len(frame)
    for i, (_, row) in enumerate(frame.iterrows()):
        name = RECALL_LABELS.get(row["system"], row["system"])
        shift = (i - (n - 1) / 2) * dodge
        ys = [float(row[f"recall@{k}"]) for k in K_LIST]
        ax.plot(
            ks + shift,
            ys,
            color=colors[row["system"]],
            marker="o",
            ms=5.5,
            lw=1.8,
            label=name,
            zorder=3,
        )
    ax.set_xticks(list(K_LIST))
    ax.set_ylim(-0.04, 1.08)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])


def _labeled_bars(ax, bars, values, inside_from: float = 0.18) -> None:
    for bar, value in zip(bars, values):
        label = f"{value:.1f}"
        if value >= inside_from:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value - 0.06,
                label,
                ha="center",
                va="top",
                color="white",
                fontsize=7.5,
            )
        else:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.03,
                label,
                ha="center",
                va="bottom",
                color=INK,
                fontsize=7.5,
            )


def render_figures() -> None:
    """Рисунки по уже посчитанным таблицам в results/."""
    _apply_style()
    FIG.mkdir(parents=True, exist_ok=True)

    h1 = pd.read_csv(RES / "h1_recall.csv")
    fig, ax = plt.subplots(figsize=(6.6, 3.45))
    _recall_line(ax, h1, {"fixed, без overlap": PLAIN, "fixed, overlap 20%": OVER})
    _finish(ax, "Fixed-size, 10 вопросов на разрезе", "k", "recall@k")
    _legend(ax)
    _save(fig, FIG / "h1_recall.png")

    ranks = pd.read_csv(RES / "retrieval_ranks.csv")
    h1_ranks = ranks[ranks["set"] == "h1"].copy()
    h1_ranks["rank"] = h1_ranks["dense_rank_in_top30"].astype(int)
    h1_ranks["label"] = h1_ranks["id"].map(H1_LABELS)
    h1_ranks = h1_ranks.sort_values("rank", ascending=False)
    fig, ax = plt.subplots(figsize=(6.6, 4.15))
    colors = [OVER if r <= 5 else ("#B45309" if r <= 10 else PLAIN) for r in h1_ranks["rank"]]
    y = np.arange(len(h1_ranks))
    ax.hlines(y, 0, h1_ranks["rank"], color=colors, lw=1.6, zorder=2)
    ax.scatter(h1_ranks["rank"], y, c=colors, s=32, zorder=3)
    for yi, rank in zip(y, h1_ranks["rank"]):
        ax.text(rank + 0.45, yi, str(int(rank)), va="center", ha="left", fontsize=8, color=INK)
    ax.axvline(5, color=OVER, ls="--", lw=0.8, alpha=0.85)
    ax.axvline(10, color="#B45309", ls="--", lw=0.8, alpha=0.7)
    ax.set_yticks(y, h1_ranks["label"])
    ax.set_xlim(0, 32)
    ax.set_xticks([1, 5, 10, 15, 20, 30])
    _finish(ax, "Место gold-chunk в индексе с overlap", "dense rank в top-30", "", grid="x")
    ax.plot([], [], color=OVER, lw=1.6, label="top-5")
    ax.plot([], [], color="#B45309", lw=1.6, label="6–10")
    ax.plot([], [], color=PLAIN, lw=1.6, label="ниже 10")
    _legend(ax, loc="upper right")
    _save(fig, FIG / "h1_ranks.png")

    short = pd.read_csv(RES / "boundary_coverage.csv")
    long = pd.read_csv(RES / "boundary_long_spans.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.55), sharey=True)
    x = np.arange(len(short))
    w = 0.36
    plain_bars = axes[0].bar(x - w / 2, short["contained_no_overlap"], w, color=PLAIN, label="без overlap", zorder=2)
    over_bars = axes[0].bar(x + w / 2, short["contained_overlap"], w, color=OVER, label="overlap 20%", zorder=2)
    for bar, value in zip(plain_bars, short["contained_no_overlap"]):
        if float(value) >= 0.05:
            axes[0].text(bar.get_x() + bar.get_width() / 2, float(value) + 0.03, _share(float(value)), ha="center", va="bottom", fontsize=7.5, color=INK)
    for bar, value in zip(over_bars, short["contained_overlap"]):
        axes[0].text(bar.get_x() + bar.get_width() / 2, float(value) + 0.03, _share(float(value)), ha="center", va="bottom", fontsize=7.5, color=INK)
    axes[0].set_xticks(x, [str(int(v)) for v in short["span_tokens"]])
    _finish(axes[0], "Окно поровну вокруг разреза", "ширина окна, токены BPE", "доля окон целиком в chunk")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    axes[1].legend(handles, legend_labels, frameon=False, loc="upper right")
    labels = [f"{int(a)}+{int(b)}" for a, b in zip(long["tokens_before_cut"], long["tokens_after_cut"])]
    x2 = np.arange(len(long))
    axes[1].bar(x2 - w / 2, long["contained_no_overlap"], w, color=PLAIN, zorder=2)
    bars = axes[1].bar(x2 + w / 2, long["contained_overlap"], w, color=OVER, zorder=2)
    for bar, value in zip(bars, long["contained_overlap"]):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.03,
            _share(float(value)),
            ha="center",
            va="bottom",
            fontsize=7.5,
            color=INK,
        )
    axes[1].set_xticks(x2, labels)
    _finish(axes[1], "Факт начинается раньше overlap", "токенов до разреза + после", "")
    for ax in axes:
        ax.set_ylim(0, 1.18)
    _save(fig, FIG / "h1_coverage.png")

    stats = pd.read_csv(RES / "chunk_stats.csv")
    summary = json.loads((RES / "summary.json").read_text(encoding="utf-8"))
    order = ["fixed, без overlap", "fixed, overlap 20%", "semantic"]
    stats = stats.set_index("system").loc[order].reset_index()
    names = [RECALL_LABELS[s] for s in stats["system"]]
    palette = [PLAIN, OVER, SEM]
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.25), constrained_layout=True)
    chunk_counts = stats["n_chunks"].to_numpy()[::-1]
    word_means = stats["mean_words"].to_numpy()[::-1]
    axes[0].barh(names[::-1], chunk_counts, color=palette[::-1], zorder=2, height=0.62)
    count_max = float(max(chunk_counts)) * 1.22
    axes[0].set_xlim(0, count_max)
    for y, value in enumerate(chunk_counts):
        axes[0].text(value + count_max * 0.015, y, f"{int(value)}", va="center", ha="left", color=INK, fontsize=8)
    extra = summary["memory"]["extra_chunks"]
    _finish(axes[0], f"Число chunks, +{extra} за overlap", "", "", grid="x")
    axes[1].barh(names[::-1], word_means, color=palette[::-1], zorder=2, height=0.62)
    word_max = float(max(word_means)) * 1.28
    axes[1].set_xlim(0, word_max)
    for y, value in enumerate(word_means):
        axes[1].text(value + word_max * 0.02, y, f"{value:.1f}", va="center", ha="left", color=INK, fontsize=8)
    _finish(axes[1], "Средняя длина, слова", "", "", grid="x")
    _save(fig, FIG / "chunk_profile.png")

    h2 = pd.read_csv(RES / "h2_recall.csv")
    fig, ax = plt.subplots(figsize=(6.6, 3.45))
    _recall_line(
        ax,
        h2,
        {"fixed, без overlap": PLAIN, "fixed, overlap 20%": OVER, "semantic": SEM},
        dodge=0.12,
    )
    _finish(ax, "Те же 10 вопросов, три нарезки", "k", "recall@k")
    _legend(ax)
    _save(fig, FIG / "h2_recall.png")

    pmcid = summary.get("similarity_plot_doc", "PMC12905746")
    vectors = np.load(CACHE / f"sent_{pmcid}.npy")
    sims = np.sum(vectors[:-1] * vectors[1:], axis=1)
    threshold = float(np.percentile(sims, 25))
    below = sims < threshold
    pd.DataFrame({"pair": np.arange(1, len(sims) + 1), "cosine": sims}).to_csv(RES / "h2_similarity.csv", index=False)
    (RES / "h2_similarity_meta.json").write_text(
        json.dumps(
            {
                "pmcid": pmcid,
                "threshold": round(threshold, 4),
                "n_pairs": int(len(sims)),
                "n_cuts": int(below.sum()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    fig, ax = plt.subplots(figsize=(6.7, 3.45))
    ax.axhspan(float(sims.min()) - 0.02, threshold, color="#C2410C", alpha=0.08, zorder=0)
    ax.plot(np.arange(1, len(sims) + 1), sims, color=DENSE, lw=0.9, zorder=2)
    ax.axhline(
        threshold,
        color=SEM,
        ls="--",
        lw=1.1,
        label=f"25-й перцентиль {threshold:.3f}, ниже {int(below.sum())} из {len(sims)}",
    )
    _finish(ax, f"{pmcid}: cosine соседних предложений", "пара соседних предложений", "cosine")
    ax.set_xlim(1, len(sims))
    ax.set_ylim(float(sims.min()) - 0.02, min(1.0, float(sims.max()) + 0.02))
    _legend(ax, loc="lower right")
    _save(fig, FIG / "h2_similarity.png")

    cases = pd.read_csv(RES / "h2_cases.csv")
    cases["label"] = cases["id"].map(H1_LABELS)
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    y = np.arange(len(cases))[::-1]
    for dx, column, color in ((0, "hit5_overlap", OVER), (1, "hit5_semantic", SEM)):
        hits = cases[column].to_numpy()
        ax.scatter(
            np.full(len(cases), dx)[hits >= 1],
            y[hits >= 1],
            s=54,
            color=color,
            zorder=3,
        )
        ax.scatter(
            np.full(len(cases), dx)[hits < 1],
            y[hits < 1],
            s=54,
            facecolors="white",
            edgecolors=color,
            linewidths=1.3,
            zorder=3,
        )
    ax.set_xticks([0, 1], ["overlap 20%", "semantic"])
    ax.set_yticks(y, cases["label"])
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(-0.7, len(cases) - 0.4)
    _finish(ax, "Кто попал в top-5", "", "")
    ax.scatter([], [], s=54, color=INK, label="в top-5")
    ax.scatter([], [], s=54, facecolors="white", edgecolors=INK, linewidths=1.3, label="нет в top-5")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2)
    _save(fig, FIG / "h2_hits.png")

    h3 = pd.read_csv(RES / "h3_recall.csv")
    methods = ["dense", "bm25", "hybrid"]
    method_labels = {"dense": "dense", "bm25": "BM25", "hybrid": "hybrid"}
    method_colors = {"dense": DENSE, "bm25": BM25, "hybrid": HYBRID}
    groups = ["hard", "easy"]
    group_labels = ["трудные", "обычные"]
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.5), sharey=True)
    x = np.arange(len(groups))
    w = 0.24
    for ax, metric, title in zip(axes, ("recall@5", "recall@1"), ("k = 5", "k = 1")):
        for i, method in enumerate(methods):
            vals = [
                float(h3[(h3["method"] == method) & (h3["group"] == group)][metric].iloc[0])
                for group in groups
            ]
            bars = ax.bar(x + (i - 1) * w, vals, w, color=method_colors[method], label=method_labels[method], zorder=2)
            _labeled_bars(ax, bars, vals)
        ax.set_xticks(x, group_labels)
        ax.set_ylim(0, 1.18)
        _finish(ax, title, "", "recall" if ax is axes[0] else "")
    _legend(axes[0], ncol=3, loc="upper right")
    _save(fig, FIG / "h3_recall.png")

    h3_ranks = ranks[ranks["set"] == "h3"].copy()
    h3_ranks["label"] = h3_ranks["id"].map(H3_LABELS)
    fig, ax = plt.subplots(figsize=(6.7, 4.45))
    y = np.arange(len(h3_ranks))[::-1]
    series = (
        ("dense_rank_in_top30", DENSE, "dense"),
        ("bm25_rank_in_top30", BM25, "BM25"),
        ("hybrid_rank_in_top30", HYBRID, "hybrid"),
    )
    ax.axvspan(0.4, 5.5, color=OVER, alpha=0.08, zorder=0)
    ax.axvline(30, color=PLAIN, ls="--", lw=0.8)
    offsets = (-0.18, 0.0, 0.18)
    for (column, color, name), offset in zip(series, offsets):
        values = pd.to_numeric(h3_ranks[column], errors="coerce").to_numpy()
        present = ~np.isnan(values)
        ax.scatter(values[present], y[present] + offset, s=32, color=color, label=name, zorder=3)
        for value, yi in zip(values[present], y[present]):
            if value > 30:
                ax.text(value + 0.6, yi + offset, str(int(value)), va="center", ha="left", fontsize=7.5, color=color)
    for yi, row in zip(y, h3_ranks.itertuples(index=False)):
        missing = [
            name
            for column, _, name in series
            if pd.isna(pd.to_numeric(getattr(row, column), errors="coerce"))
        ]
        if len(missing) == 3:
            ax.text(16, yi, "нет в top-30", ha="center", va="center", color=PLAIN, fontsize=8)
    ax.set_yticks(y, h3_ranks["label"])
    ax.set_xlim(0, 40)
    ax.set_xticks([1, 5, 10, 20, 30])
    _finish(ax, "Ранг ответа в overlap-индексе", "место в списке", "", grid="x")
    _legend(ax, loc="upper right")
    _save(fig, FIG / "h3_ranks.png")

    h4 = pd.read_csv(RES / "h4_recall.csv")
    fig, ax = plt.subplots(figsize=(6.6, 3.45))
    ks = np.array(K_LIST, dtype=float)
    by_name = {row["system"]: [float(row[f"recall@{k}"]) for k in K_LIST] for _, row in h4.iterrows()}
    ax.plot(ks, by_name["после BPE round-trip"], color=OVER, marker="o", ms=10, mfc="white", lw=0, label="BPE round-trip", zorder=2)
    ax.plot(ks, by_name["исходный текст"], color=DENSE, marker="o", ms=5.5, lw=1.8, label="исходный текст", zorder=3)
    ax.plot(ks, by_name["после WordPiece round-trip"], color=WP, marker="o", ms=5.5, lw=1.8, label="WordPiece", zorder=3)
    ax.set_xticks(list(K_LIST))
    ax.set_ylim(-0.04, 1.08)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    _finish(ax, "Один индекс, разный round-trip", "k", "recall@k")
    _legend(ax)
    _save(fig, FIG / "h4_recall.png")


def snippet(text: str, gold: str, radius: int = 90) -> str:
    pos = text.find(gold)
    if pos < 0:
        return text[:180] + "..."
    start = max(0, pos - radius)
    stop = min(len(text), pos + len(gold) + radius)
    return ("..." if start else "") + text[start:stop] + ("..." if stop < len(text) else "")


def side_by_side(docs, plain_rows, semantic_rows, n_examples=3) -> list[dict]:
    """Места, где semantic ставит границу, а fixed-size режет соседний текст посередине."""
    examples = []
    sem_by_doc: dict[str, list[dict]] = defaultdict(list)
    for row in semantic_rows:
        sem_by_doc[row["pmcid"]].append(row)
    plain_by_doc: dict[str, list[dict]] = defaultdict(list)
    for row in plain_rows:
        plain_by_doc[row["pmcid"]].append(row)
    for doc in docs:
        sem_chunks = sem_by_doc[doc["pmcid"]]
        if len(sem_chunks) < 3:
            continue
        # граница semantic — конец chunk и начало следующего
        for left, right in zip(sem_chunks, sem_chunks[1:]):
            boundary_phrase = right["text"].split()[:12]
            phrase = " ".join(boundary_phrase)
            host = next((chunk for chunk in plain_by_doc[doc["pmcid"]] if phrase in chunk["text"]), None)
            if host is None:
                continue
            # фраза не у края fixed-chunk: fixed разрезал тему не там
            tokens = host["text"].split()
            idx = host["text"].find(phrase)
            word_pos = len(host["text"][:idx].split())
            if 40 < word_pos < len(tokens) - 40:
                examples.append(
                    {
                        "pmcid": doc["pmcid"],
                        "title": doc["title"],
                        "semantic_left": left["text"][-280:],
                        "semantic_right": right["text"][:280],
                        "fixed_host": snippet(host["text"], phrase, 120),
                    }
                )
            if len(examples) >= n_examples:
                return examples
    return examples


def rank_all(questions, search_fn) -> dict[str, list[str]]:
    return {q["id"]: search_fn(q["question"]) for q in questions}


def gold_map(chunks, questions) -> dict[str, set[str]]:
    return {q["id"]: set(relevant_ids(chunks, q["gold"])) for q in questions}


def coverage_left_heavy(docs: list[dict], windows=((50, 10), (60, 20), (80, 20), (100, 20))) -> pd.DataFrame:
    rows = []
    for left, right in windows:
        total, n_plain, n_over = span_hits(docs, left, right)
        rows.append(
            {
                "tokens_before_cut": left,
                "tokens_after_cut": right,
                "n_boundaries": total,
                "contained_no_overlap": round(n_plain / total, 3),
                "contained_overlap": round(n_over / total, 3),
            }
        )
    return pd.DataFrame(rows)


def roundtrip(tokenizer, text: str) -> str:
    ids = tokenizer.encode(text, add_special_tokens=False)
    return tokenizer.decode(ids)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    docs = load_docs()
    corpus_text = " ".join(doc["text"] for doc in docs)
    assert_golds(corpus_text, H1_QUESTIONS + H3_QUESTIONS)

    plain = build_fixed_corpus(docs, overlap=0)
    overlapped = build_fixed_corpus(docs, overlap=OVERLAP)
    for doc in docs:
        ensure_offsets(doc)
    n_bpe = sum(len(doc["offsets"]) for doc in docs)
    print(f"docs={len(docs)} words={sum(len(d['tokens']) for d in docs)} bpe_tokens={n_bpe}")
    print(f"chunks no-overlap={len(plain)} overlap={len(overlapped)}")

    h1_check = [
        {
            "id": question["id"],
            "chunks_no_overlap": len(relevant_ids(plain, question["gold"])),
            "chunks_overlap": len(relevant_ids(overlapped, question["gold"])),
        }
        for question in H1_QUESTIONS
    ]
    pd.DataFrame(h1_check).to_csv(RES / "h1_containment.csv", index=False)

    width_table = coverage_by_width(docs)
    width_table.to_csv(RES / "boundary_coverage.csv", index=False)
    print(width_table.to_string(index=False))
    long_table = coverage_left_heavy(docs)
    long_table.to_csv(RES / "boundary_long_spans.csv", index=False)
    print(long_table.to_string(index=False))

    encoder = Encoder()
    print("device", encoder.device)

    plain_vec = encoder.encode([row["text"] for row in plain], "passage: ", "fixed_plain")
    over_vec = encoder.encode([row["text"] for row in overlapped], "passage: ", "fixed_overlap")
    plain_db = store_collection("fixed_no_overlap", plain, plain_vec)
    over_db = store_collection("fixed_overlap", overlapped, over_vec)

    def search_plain(question: str) -> list[str]:
        return dense_search(plain_db, encoder.query(question), CANDIDATES)

    def search_over(question: str) -> list[str]:
        return dense_search(over_db, encoder.query(question), CANDIDATES)

    h1_ranked = {
        "fixed, без overlap": rank_all(H1_QUESTIONS, search_plain),
        "fixed, overlap 20%": rank_all(H1_QUESTIONS, search_over),
    }
    h1_gold = {
        "fixed, без overlap": gold_map(plain, H1_QUESTIONS),
        "fixed, overlap 20%": gold_map(overlapped, H1_QUESTIONS),
    }
    h1_frame = pd.DataFrame(
        [{"system": name, **recalls(H1_QUESTIONS, ranked, h1_gold[name])} for name, ranked in h1_ranked.items()]
    )
    h1_frame.to_csv(RES / "h1_recall.csv", index=False)
    print(h1_frame.to_string(index=False))

    plain_name, over_name = "fixed, без overlap", "fixed, overlap 20%"
    h1_cases = [
        {
            "id": question["id"],
            "question": question["question"],
            "hit5_plain": hit_at_k(h1_ranked[plain_name][question["id"]], h1_gold[plain_name][question["id"]], 5),
            "hit5_overlap": hit_at_k(h1_ranked[over_name][question["id"]], h1_gold[over_name][question["id"]], 5),
            "n_plain": len(h1_gold[plain_name][question["id"]]),
            "n_overlap": len(h1_gold[over_name][question["id"]]),
        }
        for question in H1_QUESTIONS
    ]
    pd.DataFrame(h1_cases).to_csv(RES / "h1_cases.csv", index=False)

    # гипотеза 2
    semantic_rows = []
    sim_plot = None
    for doc in docs:
        sentences = split_sentences(doc["text"])
        sent_vec = encoder.encode(sentences, "passage: ", f"sent_{doc['pmcid']}")
        chunks, sims, threshold = semantic_chunks_from_sentences(sentences, sent_vec)
        if sim_plot is None or (len(sims) > 30 and np.nanstd(sims) > sim_plot["std"]):
            sim_plot = {"pmcid": doc["pmcid"], "title": doc["title"], "sims": sims, "threshold": threshold, "std": float(np.nanstd(sims)) if len(sims) else 0}
        for i, text in enumerate(chunks):
            semantic_rows.append(
                {
                    "id": f"{doc['pmcid']}_s{i}",
                    "pmcid": doc["pmcid"],
                    "title": doc["title"],
                    "chunk_index": i,
                    "text": text,
                }
            )
    print(f"semantic chunks={len(semantic_rows)}")
    sem_vec = encoder.encode([row["text"] for row in semantic_rows], "passage: ", "semantic")
    sem_db = store_collection("semantic", semantic_rows, sem_vec)

    def search_sem(question: str) -> list[str]:
        return dense_search(sem_db, encoder.query(question), CANDIDATES)

    h2_ranked_sem = rank_all(H1_QUESTIONS, search_sem)
    h2_gold_sem = gold_map(semantic_rows, H1_QUESTIONS)
    h2_frame = pd.concat(
        [h1_frame, pd.DataFrame([{"system": "semantic", **recalls(H1_QUESTIONS, h2_ranked_sem, h2_gold_sem)}])],
        ignore_index=True,
    )
    h2_frame.to_csv(RES / "h2_recall.csv", index=False)
    print(h2_frame.to_string(index=False))

    examples = side_by_side(docs, plain, semantic_rows, n_examples=3)
    (RES / "chunk_examples.json").write_text(json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8")
    lengths = pd.DataFrame(
        {
            "system": ["fixed, без overlap", "fixed, overlap 20%", "semantic"],
            "n_chunks": [len(plain), len(overlapped), len(semantic_rows)],
            "mean_words": [
                round(np.mean([len(r["text"].split()) for r in plain]), 1),
                round(np.mean([len(r["text"].split()) for r in overlapped]), 1),
                round(np.mean([len(r["text"].split()) for r in semantic_rows]), 1),
            ],
        }
    )
    lengths.to_csv(RES / "chunk_stats.csv", index=False)
    print(lengths.to_string(index=False))

    overlap_hit = {row["id"]: row["hit5_overlap"] for row in h1_cases}
    h2_cases = [
        {
            "id": question["id"],
            "n_semantic": len(h2_gold_sem[question["id"]]),
            "hit5_semantic": hit_at_k(h2_ranked_sem[question["id"]], h2_gold_sem[question["id"]], 5),
            "hit5_overlap": overlap_hit[question["id"]],
        }
        for question in H1_QUESTIONS
    ]
    pd.DataFrame(h2_cases).to_csv(RES / "h2_cases.csv", index=False)

    # гипотеза 3: тот же overlap-индекс, три поиска
    h3_gold = gold_map(overlapped, H3_QUESTIONS)
    bm25 = BM25Okapi([bm25_tokens(row["text"]) for row in overlapped])

    def search_dense_h3(question: str) -> list[str]:
        return dense_search(over_db, encoder.query(question), CANDIDATES)

    def search_bm25(question: str) -> list[str]:
        return bm25_search(bm25, overlapped, question, CANDIDATES)

    def search_hybrid(question: str) -> list[str]:
        return rrf_fuse(search_dense_h3(question), search_bm25(question))

    h3_ranked = {
        "dense": rank_all(H3_QUESTIONS, search_dense_h3),
        "bm25": rank_all(H3_QUESTIONS, search_bm25),
        "hybrid": rank_all(H3_QUESTIONS, search_hybrid),
    }
    h3_summary = []
    for method, ranked in h3_ranked.items():
        for group in ("hard", "easy"):
            subset = [q for q in H3_QUESTIONS if q["group"] == group]
            h3_summary.append(
                {
                    "method": method,
                    "group": group,
                    "recall@5": round(mean_hit(subset, ranked, h3_gold, PRIMARY_K), 3),
                    "recall@1": round(mean_hit(subset, ranked, h3_gold, 1), 3),
                    "recall@10": round(mean_hit(subset, ranked, h3_gold, 10), 3),
                }
            )
    h3_frame = pd.DataFrame(h3_summary)
    h3_frame.to_csv(RES / "h3_recall.csv", index=False)
    print(h3_frame.to_string(index=False))

    pd.DataFrame(
        [
            {
                "id": question["id"],
                "group": question["group"],
                "question": question["question"],
                "n_relevant": len(h3_gold[question["id"]]),
                "hit5_dense": hit_at_k(h3_ranked["dense"][question["id"]], h3_gold[question["id"]], 5),
                "hit5_bm25": hit_at_k(h3_ranked["bm25"][question["id"]], h3_gold[question["id"]], 5),
                "hit5_hybrid": hit_at_k(h3_ranked["hybrid"][question["id"]], h3_gold[question["id"]], 5),
            }
            for question in H3_QUESTIONS
        ]
    ).to_csv(RES / "h3_cases.csv", index=False)

    # гипотеза 4C: тот же индекс, другой round-trip перед embedding
    bpe = AutoTokenizer.from_pretrained(BPE_NAME)
    wp = AutoTokenizer.from_pretrained(WP_NAME)
    demo_words = ["immunohistochemistry", "HER2-low", "Ki-67", "E-cadherin", "trastuzumab", "SP142"]
    demo_rows = []
    for word in demo_words:
        demo_rows.append(
            {
                "word": word,
                "bpe": " ".join(bpe.tokenize(word)),
                "wordpiece": " ".join(wp.tokenize(word)),
            }
        )
    pd.DataFrame(demo_rows).to_csv(RES / "h4_token_splits.csv", index=False)
    print(pd.DataFrame(demo_rows).to_string(index=False))

    bpe_texts = [roundtrip(bpe, row["text"]) for row in overlapped]
    wp_texts = [roundtrip(wp, row["text"]) for row in overlapped]
    original_texts = [row["text"] for row in overlapped]
    changed = {
        "bpe_changed_fraction": round(np.mean([a != b for a, b in zip(original_texts, bpe_texts)]), 3),
        "wordpiece_changed_fraction": round(np.mean([a != b for a, b in zip(original_texts, wp_texts)]), 3),
    }
    bpe_rows = [{**row, "text": text} for row, text in zip(overlapped, bpe_texts)]
    wp_rows = [{**row, "text": text} for row, text in zip(overlapped, wp_texts)]
    bpe_vec = encoder.encode(bpe_texts, "passage: ", "bpe_norm")
    wp_vec = encoder.encode(wp_texts, "passage: ", "wp_norm")
    changed["mean_cosine_bpe_vs_original"] = round(float(np.mean(np.sum(bpe_vec * over_vec, axis=1))), 4)
    changed["mean_cosine_wordpiece_vs_original"] = round(float(np.mean(np.sum(wp_vec * over_vec, axis=1))), 4)
    (RES / "h4_normalization.json").write_text(json.dumps(changed, indent=2), encoding="utf-8")

    bpe_db = store_collection("bpe_norm", bpe_rows, bpe_vec)
    wp_db = store_collection("wordpiece_norm", wp_rows, wp_vec)

    def search_bpe(question: str) -> list[str]:
        return dense_search(bpe_db, encoder.query(question), CANDIDATES)

    def search_wp(question: str) -> list[str]:
        return dense_search(wp_db, encoder.query(question), CANDIDATES)

    h4_ranked = {
        "исходный текст": h3_ranked["dense"],
        "после BPE round-trip": rank_all(H3_QUESTIONS, search_bpe),
        "после WordPiece round-trip": rank_all(H3_QUESTIONS, search_wp),
    }
    h4_frame = pd.DataFrame(
        [{"system": name, **recalls(H3_QUESTIONS, ranked, h3_gold)} for name, ranked in h4_ranked.items()]
    )
    h4_frame.to_csv(RES / "h4_recall.csv", index=False)
    print(h4_frame.to_string(index=False))

    rank_rows = [
        {
            "id": question["id"],
            "set": "h1",
            "dense_rank_in_top30": first_rank(h1_ranked[over_name][question["id"]], h1_gold[over_name][question["id"]]),
        }
        for question in H1_QUESTIONS
    ]
    rank_rows += [
        {
            "id": question["id"],
            "set": "h3",
            "dense_rank_in_top30": first_rank(h3_ranked["dense"][question["id"]], h3_gold[question["id"]]),
            "bm25_rank_in_top30": first_rank(h3_ranked["bm25"][question["id"]], h3_gold[question["id"]]),
            "hybrid_rank_in_top30": first_rank(h3_ranked["hybrid"][question["id"]], h3_gold[question["id"]]),
        }
        for question in H3_QUESTIONS
    ]
    pd.DataFrame(rank_rows).to_csv(RES / "retrieval_ranks.csv", index=False)

    memory = {
        "chars_no_overlap": sum(len(r["text"]) for r in plain),
        "chars_overlap": sum(len(r["text"]) for r in overlapped),
        "extra_chars": sum(len(r["text"]) for r in overlapped) - sum(len(r["text"]) for r in plain),
        "extra_chunks": len(overlapped) - len(plain),
    }
    summary = {
        "n_docs": len(docs),
        "n_words": sum(len(d["tokens"]) for d in docs),
        "n_bpe_tokens": sum(len(d["offsets"]) for d in docs),
        "tokenizer": BPE_NAME,
        "model": MODEL_NAME,
        "chunk_size": CHUNK_SIZE,
        "overlap": OVERLAP,
        "memory": memory,
        "h4_normalization": changed,
        "similarity_plot_doc": sim_plot["pmcid"],
    }
    (RES / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    render_figures()


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "figures":
        render_figures()
    else:
        main()
