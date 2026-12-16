from dataclasses import dataclass, field

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer


@dataclass
class CandidatePair:
    mention_id: str
    mention: str
    gliner_type: str
    sentence: str
    qid: str
    label: str
    description: str | None = None
    aliases: list[str] = field(default_factory=list)
    start: int | None = None
    end: int | None = None


def format_query(item: CandidatePair) -> str:
    type_part = f" ({item.gliner_type})" if item.gliner_type else ""
    return f"{item.mention}{type_part}: {item.sentence}"


def format_candidate(item: CandidatePair, max_aliases: int = 3) -> str:
    seen_lower = {item.label.strip().lower()}
    clean_aliases: list[str] = []

    for alias in item.aliases or []:
        stripped = alias.strip()
        key = stripped.lower()
        if stripped and key not in seen_lower:
            seen_lower.add(key)
            clean_aliases.append(stripped)
            if len(clean_aliases) == max_aliases:
                break

    parts = [item.label.strip()]
    if clean_aliases:
        parts.append(f"Aliases: {', '.join(clean_aliases)}")
    if item.description and item.description.strip():
        parts.append(item.description.strip())

    return " | ".join(parts)


def format_query_short(item: CandidatePair) -> str:
    # Option B (ablation): anchor on mention + type, avoiding full-sentence noise
    # when the mention itself is already specific (e.g., "stratospheric aerosol injection").
    type_part = f" ({item.gliner_type})" if item.gliner_type else ""
    return f"{item.mention}{type_part}"


def format_candidate_short(item: CandidatePair) -> str:
    # Keep label + description; avoid appending raw aliases by default.
    if item.description:
        return f"{item.label}: {item.description}"
    return item.label


def context_with_mention_tags(item: CandidatePair) -> str:
    if item.start is None or item.end is None:
        return item.sentence
    return (
        f"{item.sentence[: item.start]}"
        f"[M]{item.sentence[item.start : item.end]}[/M]"
        f"{item.sentence[item.end :]}"
    )


def format_query_cross_encoder(item: CandidatePair) -> str:
    type_part = item.gliner_type or ""
    return (
        f"Mention: [M]{item.mention}[/M] | "
        f"Type: {type_part} | "
        f"Context: {context_with_mention_tags(item)}"
    )


def format_candidate_cross_encoder(item: CandidatePair) -> str:
    aliases = ", ".join(item.aliases[:3]) if item.aliases else ""
    parts = [f"Label: {item.label}"]
    if aliases:
        parts.append(f"Aliases: {aliases}")
    if item.description:
        parts.append(f"Description: {item.description}")
    return " | ".join(parts)


def score_pairs(
    pairs: list[CandidatePair],
    model_name: str = "BAAI/bge-large-en-v1.5",
    batch_size: int = 128,
    max_aliases: int = 3,
) -> list[dict]:
    model = SentenceTransformer(model_name)

    query_texts = [format_query_short(p) for p in pairs]
    cand_texts = [format_candidate_short(p) for p in pairs]

    unique_queries = list(dict.fromkeys(query_texts))
    unique_cands = list(dict.fromkeys(cand_texts))

    q_emb = model.encode(
        unique_queries,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    c_emb = model.encode(
        unique_cands,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    q_to_idx = {text: idx for idx, text in enumerate(unique_queries)}
    c_to_idx = {text: idx for idx, text in enumerate(unique_cands)}

    q_indices = np.array([q_to_idx[t] for t in query_texts])
    c_indices = np.array([c_to_idx[t] for t in cand_texts])

    scores = np.sum(q_emb[q_indices] * c_emb[c_indices], axis=1)

    return [
        {
            "mention_id": pair.mention_id,
            "qid": pair.qid,
            "score": float(score),
            "candidate_text": cand_text,
        }
        for pair, score, cand_text in zip(pairs, scores, cand_texts)
    ]


def score_pairs_cross_encoder(
    pairs: list[CandidatePair],
    model_name: str = "Alibaba-NLP/gte-reranker-modernbert-base",
    batch_size: int = 32,
    max_length: int = 512,
) -> list[dict]:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        dtype=dtype,
    )
    model.to(device)
    model.eval()

    query_texts = [format_query_cross_encoder(p) for p in pairs]
    cand_texts = [format_candidate_cross_encoder(p) for p in pairs]

    scores = []
    with torch.no_grad():
        for start in range(0, len(pairs), batch_size):
            batch_queries = query_texts[start : start + batch_size]
            batch_cands = cand_texts[start : start + batch_size]
            inputs = tokenizer(
                batch_queries,
                batch_cands,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            logits = model(**inputs, return_dict=True).logits.view(-1).float()
            scores.extend(torch.sigmoid(logits).cpu().tolist())

    return [
        {
            "mention_id": pair.mention_id,
            "qid": pair.qid,
            "score": float(score),
            "candidate_text": cand_text,
        }
        for pair, score, cand_text in zip(pairs, scores, cand_texts)
    ]


if __name__ == "__main__":
    sample_pairs = [
        CandidatePair(
            mention_id="m_001",
            mention="AMOC",
            gliner_type="physical phenomenon",
            sentence=(
                "Weakening of the AMOC could disrupt regional precipitation patterns."
            ),
            qid="Q642423",
            label="Atlantic meridional overturning circulation",
            description="system of ocean currents in the Atlantic Ocean",
            aliases=[
                "AMOC",
                "Atlantic meridional overturning circulation",
                "MOC",
                "meridional overturning circulation",
            ],
        ),
        CandidatePair(
            mention_id="m_002",
            mention="AMOC",
            gliner_type="physical phenomenon",
            sentence=(
                "Weakening of the AMOC could disrupt regional precipitation patterns."
            ),
            qid="Q999999",
            label="Ocean current",
            description=None,
            aliases=[],
        ),
    ]

    for row in score_pairs(sample_pairs):
        print(row)


def build_candidate_pairs(df):
    return [
        CandidatePair(
            mention_id=row.id,
            mention=row.mention,
            gliner_type=row.ner_type,
            sentence=row.sentence,
            qid=candidate["qid"],
            label=candidate["label"] or "",
            description=candidate["description"],
            aliases=list(candidate["aliases"] or []),
            start=row.start,
            end=row.end,
        )
        for row in df.itertuples()
        for candidate in row.candidates
    ]
