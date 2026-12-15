"""Modal GPU services for TriGate-SLM (Phase 3 v3 — Zero-LLM Encoder-Only Write Path).

Deploy from repo root:
    .venv/bin/modal deploy phase3_v3/modal_services_v3.py

Services under Modal app ``trigate-phase3-v3-gpu`` (completely separate from v2/v2.1):
1. ``SlmEncoderService`` (1x T4 GPU, <4 GB VRAM total):
   - ``BAAI/bge-m3`` dense embeddings (batched, L2-normalized)
   - ``urchade/gliner_medium-v2.1`` zero-shot span extraction
   - ``MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`` zero-shot NLI attribution & update classifier
2. ``qwen_reader_7b`` (L4 GPU, vLLM OpenAI-compatible web server):
   - ``Qwen/Qwen2.5-7B-Instruct`` for query-time tool selection & argument generation ONLY.

Notice: ZERO write-path generative LLM containers!
"""
import subprocess
from time import perf_counter
from typing import Any

import modal

APP_NAME = "trigate-phase3-v3-gpu"
HF_CACHE_DIR = "/root/.cache/huggingface"

app = modal.App(APP_NAME)
hf_volume = modal.Volume.from_name("trigate-hf-cache", create_if_missing=True)

slm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.6",
        "transformers>=4.46,<5",
        "sentence-transformers>=3.3",
        "gliner>=0.2.13",
        "sentencepiece==0.2.0",
        "protobuf>=5,<7",
        "numpy>=1.26",
        "huggingface_hub>=0.26",
    )
    .env({"HF_HOME": HF_CACHE_DIR, "TOKENIZERS_PARALLELISM": "false"})
)

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "vllm>=0.7.3",
        "huggingface_hub>=0.26",
    )
    .env({"HF_HOME": HF_CACHE_DIR, "VLLM_LOGGING_LEVEL": "WARNING"})
)


@app.cls(
    gpu="T4",
    image=slm_image,
    volumes={HF_CACHE_DIR: hf_volume},
    scaledown_window=300,
    timeout=600,
    max_containers=4,
)
class SlmEncoderService:
    """Hosts BGE-M3 + GLiNER + DeBERTa-v3-NLI on a single T4 GPU (<4 GB VRAM)."""

    embed_model_name: str = modal.parameter(default="BAAI/bge-m3")
    gliner_model_name: str = modal.parameter(default="urchade/gliner_medium-v2.1")
    nli_model_name: str = modal.parameter(default="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")

    @modal.enter()
    def load(self) -> None:
        import torch
        from gliner import GLiNER
        from sentence_transformers import SentenceTransformer
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.embedder = SentenceTransformer(self.embed_model_name, device=self.device)
        self.embedder.max_seq_length = 512
        if self.device == "cuda":
            self.embedder.half()

        self.gliner = GLiNER.from_pretrained(self.gliner_model_name)
        self.gliner.to(self.device)
        self.gliner.eval()

        self.nli_tokenizer = AutoTokenizer.from_pretrained(self.nli_model_name)
        self.nli_model = AutoModelForSequenceClassification.from_pretrained(self.nli_model_name)
        if self.device == "cuda":
            self.nli_model.half()
        self.nli_model.to(self.device)
        self.nli_model.eval()

        # Resolve entailment class index dynamically from config.id2label (never hardcode!)
        id2label = getattr(self.nli_model.config, "id2label", {}) or {}
        self.entail_idx = 0
        for idx, lbl in id2label.items():
            if "entail" in str(lbl).lower():
                self.entail_idx = int(idx)
                break
        hf_volume.commit()

    @modal.method()
    def embed_batch(self, texts: list[str], batch_size: int = 16) -> dict[str, Any]:
        if not texts:
            return {"embeddings": [], "latency_ms": 0.0, "estimated_tokens": 0}
        t0 = perf_counter()
        clipped = [s[:2000] for s in texts]
        vecs = self.embedder.encode(
            clipped,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        ms = (perf_counter() - t0) * 1000.0
        est_tokens = sum(max(1, len(s.split())) for s in texts)
        return {"embeddings": vecs.tolist(), "latency_ms": ms, "estimated_tokens": est_tokens}

    @modal.method()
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

    @modal.method()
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
            for start in range(0, len(pair_p), batch_size):
                bp = pair_p[start : start + batch_size]
                bh = pair_h[start : start + batch_size]
                enc = self.nli_tokenizer(
                    bp,
                    bh,
                    padding=True,
                    truncation=True,
                    max_length=384,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.nli_model(**enc).logits.float()
                probs = torch.softmax(logits, dim=-1)[:, self.entail_idx]
                probs_all.extend(probs.cpu().tolist())

        n_h = len(hypotheses)
        matrix = [probs_all[i * n_h : (i + 1) * n_h] for i in range(len(premises))]
        ms = (perf_counter() - t0) * 1000.0
        return {"entailment_scores": matrix, "latency_ms": ms}

    @modal.method()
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
            for start in range(0, len(pair_p), 64):
                enc = self.nli_tokenizer(
                    pair_p[start : start + 64],
                    pair_h[start : start + 64],
                    padding=True,
                    truncation=True,
                    max_length=384,
                    return_tensors="pt",
                ).to(self.device)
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
                batch_size=16,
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


@app.function(
    gpu="L4",
    image=vllm_image,
    volumes={HF_CACHE_DIR: hf_volume},
    scaledown_window=300,
    timeout=900,
    max_containers=4,
)
@modal.concurrent(max_inputs=24)
@modal.web_server(port=8000, startup_timeout=360)
def qwen_reader_7b() -> None:
    """OpenAI-compatible vLLM server for query-time Reader ONLY (Qwen/Qwen2.5-7B-Instruct)."""
    cmd = [
        "vllm",
        "serve",
        "Qwen/Qwen2.5-7B-Instruct",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--dtype",
        "auto",
        "--max-model-len",
        "8192",
        "--gpu-memory-utilization",
        "0.90",
        "--enable-prefix-caching",
        "--served-model-name",
        "Qwen/Qwen2.5-7B-Instruct",
    ]
    subprocess.Popen(cmd)


@app.function(
    gpu="A100-80GB",
    image=vllm_image,
    volumes={HF_CACHE_DIR: hf_volume},
    scaledown_window=300,
    timeout=1200,
    max_containers=2,
)
@modal.concurrent(max_inputs=16)
@modal.web_server(port=8000, startup_timeout=600)
def qwen_reader_32b() -> None:
    """OpenAI-compatible vLLM server for query-time 32B Reader ONLY (Qwen/Qwen2.5-32B-Instruct)."""
    cmd = [
        "vllm",
        "serve",
        "Qwen/Qwen2.5-32B-Instruct",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "8192",
        "--gpu-memory-utilization",
        "0.92",
        "--enable-prefix-caching",
        "--served-model-name",
        "Qwen/Qwen2.5-32B-Instruct",
    ]
    subprocess.Popen(cmd)
