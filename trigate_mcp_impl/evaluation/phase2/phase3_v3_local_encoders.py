"""Local version of the actual Phase 3 v3 Modal encoder service.
Same model IDs, fused NLI/GLiNER/BGE algorithm, clipping and thresholds.
Smaller batches and independent device placement for Windows 4GB VRAM.
"""
from __future__ import annotations
import os
from time import perf_counter
from typing import Any


class LocalEncoderService:
    def __init__(self):
        import torch
        from gliner import GLiNER
        from sentence_transformers import SentenceTransformer
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        default_gpu = "cuda" if torch.cuda.is_available() else "cpu"
        self.embed_device = os.environ.get("TRIGATE_V3_EMBED_DEVICE", default_gpu)
        self.nli_device = os.environ.get("TRIGATE_V3_NLI_DEVICE", default_gpu)
        self.gliner_device = os.environ.get("TRIGATE_V3_GLINER_DEVICE", "cpu")
        self.embed_batch_size = int(os.environ.get("TRIGATE_V3_EMBED_BATCH", "4"))
        self.nli_batch_size = int(os.environ.get("TRIGATE_V3_NLI_BATCH", "8"))
        if min(self.embed_batch_size, self.nli_batch_size) < 1:
            raise ValueError("Encoder batch sizes must be positive")
        self.embed_model_name = "BAAI/bge-m3"
        self.gliner_model_name = "urchade/gliner_medium-v2.1"
        self.nli_model_name = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
        print("[Phase3 v3 local] Loading BGE-M3 on", self.embed_device, flush=True)
        self.embedder = SentenceTransformer(self.embed_model_name, device="cpu")
        self.embedder.max_seq_length = 512
        if self.embed_device.startswith("cuda"):
            self.embedder.half()
        self.embedder.to(self.embed_device)
        self.embedder.eval()
        print("[Phase3 v3 local] Loading GLiNER on", self.gliner_device, flush=True)
        self.gliner = GLiNER.from_pretrained(self.gliner_model_name)
        self.gliner.to(self.gliner_device)
        self.gliner.eval()
        print("[Phase3 v3 local] Loading DeBERTa on", self.nli_device, flush=True)
        self.nli_tokenizer = AutoTokenizer.from_pretrained(self.nli_model_name)
        self.nli_model = AutoModelForSequenceClassification.from_pretrained(self.nli_model_name)
        if self.nli_device.startswith("cuda"):
            self.nli_model.half()
        self.nli_model.to(self.nli_device)
        self.nli_model.eval()
        labels = getattr(self.nli_model.config, "id2label", {}) or {}
        self.entail_idx = next((int(i) for i, lbl in labels.items() if "entail" in str(lbl).lower()), None)
        if self.entail_idx is None:
            raise RuntimeError("NLI checkpoint does not expose an entailment label")

    def metadata(self):
        return {
            "embedding_model": self.embed_model_name, "gliner_model": self.gliner_model_name,
            "nli_model": self.nli_model_name,
            "embedding_device": self.embed_device, "gliner_device": self.gliner_device,
            "nli_device": self.nli_device, "embedding_batch": self.embed_batch_size,
            "nli_batch": self.nli_batch_size,
            "embedding_dtype": str(next(self.embedder.parameters()).dtype),
            "gliner_dtype": str(next(self.gliner.parameters()).dtype),
            "nli_dtype": str(next(self.nli_model.parameters()).dtype),
            "embedding_token_count": "estimated whitespace word count, not billing tokens",
        }

    def embed_batch(self, texts: list[str], batch_size: int = 16) -> dict[str, Any]:
        if not texts:
            return {"embeddings": [], "latency_ms": 0.0, "estimated_tokens": 0}
        t0 = perf_counter()
        clipped = [s[:2000] for s in texts]
        vecs = self.embedder.encode(
            clipped,
            batch_size=min(batch_size, self.embed_batch_size),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        ms = (perf_counter() - t0) * 1000.0
        est_tokens = sum(max(1, len(s.split())) for s in texts)
        return {"embeddings": vecs.tolist(), "latency_ms": ms, "estimated_tokens": est_tokens}

    def extract_spans(self, text: str, labels: list[str], threshold: float = 0.30) -> dict[str, Any]:
        if not text.strip() or not labels:
            return {"spans": [], "latency_ms": 0.0}
        t0 = perf_counter()
        max_chars = 1800
        chunks = [text[i : i + max_chars] for i in range(0, len(text), max_chars)]
        seen: set[tuple[str, str]] = set()
        spans: list[dict[str, Any]] = []
        offset = 0
        for chunk in chunks:
            preds = self.gliner.predict_entities(chunk, labels, threshold=threshold)
            for p in preds:
                key = (p["label"], p["text"].strip())
                if not key[1] or key in seen:
                    continue
                seen.add(key)
                spans.append(
                    {
                        "text": p["text"].strip(),
                        "label": p["label"],
                        "score": float(p.get("score", 0.0)),
                        "start": int(p.get("start", 0)) + offset,
                        "end": int(p.get("end", 0)) + offset,
                    }
                )
            offset += len(chunk)
        ms = (perf_counter() - t0) * 1000.0
        return {"spans": spans, "latency_ms": ms}

    def nli_score(self, premises: list[str], hypotheses: list[str], batch_size: int = 64) -> dict[str, Any]:
        """Compute entailment probability matrix [len(premises)][len(hypotheses)] in one batched T4 call."""
        import torch

        if not premises or not hypotheses:
            return {"entailment_scores": [], "latency_ms": 0.0}
        t0 = perf_counter()
        pair_p: list[str] = []
        pair_h: list[str] = []
        for p in premises:
            for h in hypotheses:
                pair_p.append(p[:1000])
                pair_h.append(h)

        probs_all: list[float] = []
        with torch.no_grad():
            for start in range(0, len(pair_p), min(batch_size, self.nli_batch_size)):
                bp = pair_p[start : start + min(batch_size, self.nli_batch_size)]
                bh = pair_h[start : start + min(batch_size, self.nli_batch_size)]
                enc = self.nli_tokenizer(
                    bp,
                    bh,
                    padding=True,
                    truncation=True,
                    max_length=384,
                    return_tensors="pt",
                ).to(self.nli_device)
                logits = self.nli_model(**enc).logits.float()
                probs = torch.softmax(logits, dim=-1)[:, self.entail_idx]
                probs_all.extend(probs.cpu().tolist())

        n_h = len(hypotheses)
        matrix = [probs_all[i * n_h : (i + 1) * n_h] for i in range(len(premises))]
        ms = (perf_counter() - t0) * 1000.0
        return {"entailment_scores": matrix, "latency_ms": ms}

    def analyze_clauses_fused(
        self,
        turn_text: str,
        clauses: list[str],
        gliner_labels: list[str],
        nli_hypotheses: list[str],
        gliner_threshold: float = 0.30,
    ) -> dict[str, Any]:
        """Single-RPC fused T4 write pass: DeBERTa-v3-NLI -> GLiNER (kept clauses only) -> BGE-M3 embeddings."""
        import torch

        if not clauses:
            return {
                "entailment_scores": [],
                "spans_by_clause": {},
                "turn_embedding": [],
                "clause_embeddings": {},
                "span_embeddings": {},
                "nli_ms": 0.0,
                "gliner_ms": 0.0,
                "embed_ms": 0.0,
                "estimated_tokens": 0,
            }

        # 1. Batched DeBERTa-v3-NLI scoring
        premises = list(clauses) + ([turn_text] if len(clauses) > 1 else [])
        t_nli = perf_counter()
        pair_p: list[str] = []
        pair_h: list[str] = []
        for p in premises:
            p_clip = p[:1000]
            for h in nli_hypotheses:
                pair_p.append(p_clip)
                pair_h.append(h)

        probs_all: list[float] = []
        with torch.no_grad():
            for start in range(0, len(pair_p), self.nli_batch_size):
                enc = self.nli_tokenizer(
                    pair_p[start : start + self.nli_batch_size],
                    pair_h[start : start + self.nli_batch_size],
                    padding=True,
                    truncation=True,
                    max_length=384,
                    return_tensors="pt",
                ).to(self.nli_device)
                logits = self.nli_model(**enc).logits.float()
                probs = torch.softmax(logits, dim=-1)[:, self.entail_idx]
                probs_all.extend(probs.cpu().tolist())
        nli_ms = (perf_counter() - t_nli) * 1000.0
        n_h = len(nli_hypotheses)
        nli_matrix = [probs_all[i * n_h : (i + 1) * n_h] for i in range(len(premises))]

        # 2. GLiNER ONLY on clauses not rejected by NLI (H_OTHER=1 < 0.35 and H_HYP=2 < 0.50)
        t_gl = perf_counter()
        spans_by_clause: dict[str, list[dict[str, Any]]] = {}
        kept_indices: list[int] = []
        span_texts: list[str] = []
        for idx, cl in enumerate(clauses):
            sc = nli_matrix[idx]
            if len(sc) >= 3 and (sc[1] >= 0.35 or sc[2] >= 0.50):
                continue
            kept_indices.append(idx)
            if not gliner_labels or not cl.strip():
                spans_by_clause[str(idx)] = []
                continue
            seen_sp: set[tuple[str, str]] = set()
            cl_spans: list[dict[str, Any]] = []
            max_chars = 1800
            for off in range(0, len(cl), max_chars):
                chunk = cl[off : off + max_chars]
                for p in self.gliner.predict_entities(chunk, gliner_labels, threshold=gliner_threshold):
                    k = (p["label"], p["text"].strip())
                    if not k[1] or k in seen_sp:
                        continue
                    seen_sp.add(k)
                    cl_spans.append(
                        {
                            "text": k[1],
                            "label": k[0],
                            "score": float(p.get("score", 0.0)),
                            "start": int(p.get("start", 0)) + off,
                            "end": int(p.get("end", 0)) + off,
                        }
                    )
                    span_texts.append(f"{k[0]}: {k[1]}")
            spans_by_clause[str(idx)] = cl_spans
        gliner_ms = (perf_counter() - t_gl) * 1000.0

        # 3. Single batched BGE-M3 embedding pass for turn + kept clauses + spans (only if any clause kept)
        t_emb = perf_counter()
        turn_emb: list[float] = []
        clause_embs: dict[str, list[float]] = {}
        span_embs: dict[str, list[float]] = {}
        est_tokens = 0
        if kept_indices:
            kept_clause_texts = [clauses[i] for i in kept_indices]
            uniq_texts = list(dict.fromkeys([turn_text] + kept_clause_texts + span_texts))
            clipped = [s[:2000] for s in uniq_texts]
            vecs = self.embedder.encode(
                clipped,
                batch_size=self.embed_batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            vec_map = {t: v.tolist() for t, v in zip(uniq_texts, vecs)}
            turn_emb = vec_map.get(turn_text, [])
            for ct in kept_clause_texts:
                clause_embs[ct] = vec_map[ct]
            for st in dict.fromkeys(span_texts):
                span_embs[st] = vec_map[st]
            est_tokens = sum(max(1, len(s.split())) for s in uniq_texts)
        embed_ms = (perf_counter() - t_emb) * 1000.0

        return {
            "entailment_scores": nli_matrix,
            "spans_by_clause": spans_by_clause,
            "turn_embedding": turn_emb,
            "clause_embeddings": clause_embs,
            "span_embeddings": span_embs,
            "nli_ms": nli_ms,
            "gliner_ms": gliner_ms,
            "embed_ms": embed_ms,
            "estimated_tokens": est_tokens,
        }
