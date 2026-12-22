"""Modal GPU service for TriGate-Persistent (v2 Unified 2-Encoder Stack, ~2.1 GB VRAM on 1x T4).

Deploy from repo root:
    .venv/bin/modal deploy trigate_persistent/modal_encoder.py

Reuses the existing ``trigate-hf-cache`` Modal volume with ONLY 2 lightweight encoders (zero GLiNER!):
  1. ``BAAI/bge-m3`` (fp16, dim=1024) -- L2-normalized dense embeddings for TaskSlot & ToolsFrame routing
  2. ``MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`` (~184M, fp16) -- write-time NLI governance only
     (0 DeBERTa calls on read/query!)

Query-time Readers (`qwen_reader_7b` on L4, `qwen_reader_32b` on A100-80GB) run strictly at query time
and are completely swappable with any OpenAI-compatible API (Gemini, GPT, Ollama, etc.).
"""
import subprocess
from time import perf_counter
from typing import Any

import modal

APP_NAME = "trigate-persistent-gpu"
HF_CACHE_DIR = "/root/.cache/huggingface"

app = modal.App(APP_NAME)
hf_volume = modal.Volume.from_name("trigate-hf-cache", create_if_missing=True)

slm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.6",
        "transformers>=4.46,<5",
        "sentence-transformers>=3.3",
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

DEFAULT_GOV_HYPOTHESES: tuple[str, ...] = (
    "This is about someone else, not me.",
    "I am changing, updating, or replacing my previous choice or plan.",
    "This states an ongoing personal preference or standing rule.",
)


@app.cls(
    gpu="T4",
    image=slm_image,
    volumes={HF_CACHE_DIR: hf_volume},
    scaledown_window=300,
    timeout=600,
    max_containers=4,
)
class PersistentEncoderService:
    """Single-T4 (~2.1 GB VRAM) 2-encoder service (BGE-M3 + DeBERTa-v3-NLI, zero GLiNER)."""

    embed_model_name: str = modal.parameter(default="BAAI/bge-m3")
    nli_model_name: str = modal.parameter(default="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")

    @modal.enter()
    def load(self) -> None:
        import torch
        from sentence_transformers import SentenceTransformer
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.embedder = SentenceTransformer(self.embed_model_name, device=self.device)
        self.embedder.max_seq_length = 512
        if self.device == "cuda":
            self.embedder.half()

        self.nli_tokenizer = AutoTokenizer.from_pretrained(self.nli_model_name)
        self.nli_model = AutoModelForSequenceClassification.from_pretrained(self.nli_model_name)
        if self.device == "cuda":
            self.nli_model.half()
        self.nli_model.to(self.device)
        self.nli_model.eval()

        id2label = getattr(self.nli_model.config, "id2label", {}) or {}
        self.entail_idx = 0
        for idx, lbl in id2label.items():
            if "entail" in str(lbl).lower():
                self.entail_idx = int(idx)
                break
        hf_volume.commit()

    def _run_nli_matrix(self, premises: list[str], hypotheses: list[str], batch_size: int = 64) -> list[list[float]]:
        import torch

        if not premises or not hypotheses:
            return []
        pair_p: list[str] = []
        pair_h: list[str] = []
        for p in premises:
            p_clip = p[:1000]
            for h in hypotheses:
                pair_p.append(p_clip)
                pair_h.append(h)

        probs_all: list[float] = []
        with torch.no_grad():
            for start in range(0, len(pair_p), batch_size):
                enc = self.nli_tokenizer(
                    pair_p[start : start + batch_size],
                    pair_h[start : start + batch_size],
                    padding=True,
                    truncation=True,
                    max_length=384,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.nli_model(**enc).logits.float()
                probs = torch.softmax(logits, dim=-1)[:, self.entail_idx]
                probs_all.extend(probs.cpu().tolist())
        n_h = len(hypotheses)
        return [probs_all[i * n_h : (i + 1) * n_h] for i in range(len(premises))]

    @modal.method()
    def embed_batch(self, texts: list[str], batch_size: int = 64) -> dict[str, Any]:
        import numpy as np

        if not texts:
            return {"embeddings_fp16": b"", "dim": 0, "count": 0, "latency_ms": 0.0}
        t0 = perf_counter()
        vecs = self.embedder.encode(
            [s[:1600] for s in texts],
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        arr = np.asarray(vecs, dtype=np.float16)
        return {
            "embeddings_fp16": arr.tobytes(),
            "dim": int(arr.shape[1]) if arr.ndim == 2 else 0,
            "count": int(arr.shape[0]),
            "latency_ms": (perf_counter() - t0) * 1000.0,
        }

    @modal.method()
    def nli_score_pairs(
        self,
        premises: list[str],
        hypotheses: list[str],
        batch_size: int = 128,
        max_length: int = 320,
    ) -> dict[str, Any]:
        """Fast batched DeBERTa-v3-NLI scoring for aligned (premise[i], hypothesis[i]) pairs."""
        import torch

        if not premises or len(premises) != len(hypotheses):
            return {"scores": [], "latency_ms": 0.0}
        t0 = perf_counter()
        probs_all: list[float] = []
        with torch.no_grad():
            for start in range(0, len(premises), batch_size):
                bp = [p[:900] for p in premises[start : start + batch_size]]
                bh = [h[:300] for h in hypotheses[start : start + batch_size]]
                enc = self.nli_tokenizer(
                    bp,
                    bh,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.nli_model(**enc).logits.float()
                probs = torch.softmax(logits, dim=-1)[:, self.entail_idx]
                probs_all.extend(probs.cpu().tolist())
        return {"scores": probs_all, "latency_ms": (perf_counter() - t0) * 1000.0}

    @modal.method()
    def encode_and_govern_turn(
        self,
        turn_text: str,
        governance_hypotheses: list[str] | None = None,
    ) -> dict[str, Any]:
        """Unified v2 write-time single RPC: 1 BGE-M3 fp16 vector + 3 DeBERTa governance floats."""
        import numpy as np

        hyps = list(governance_hypotheses or DEFAULT_GOV_HYPOTHESES)
        t0 = perf_counter()
        vec = self.embedder.encode(
            [turn_text[:1600]],
            batch_size=1,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        arr = np.asarray(vec, dtype=np.float16)
        nli_row = self._run_nli_matrix([turn_text[:900]], hyps)[0]
        return {
            "embedding_fp16": arr.tobytes(),
            "dim": int(arr.shape[0]),
            "governance_scores": [float(x) for x in nli_row],
            "latency_ms": (perf_counter() - t0) * 1000.0,
        }

    @modal.method()
    def analyze_turn_fused(
        self,
        turn_text: str,
        clauses: list[str],
        phase_a_hypotheses: list[str],
        phase_b_hypotheses: list[str],
        task_catalog: list[dict[str, Any]],
        nli_other_thr: float = 0.35,
        nli_hyp_thr: float = 0.50,
        task_route_thr: float = 0.42,
    ) -> dict[str, Any]:
        """Single-RPC 2-encoder T4 pass for Hook 1 (BGE-M3 + DeBERTa-v3-NLI, zero GLiNER):
        1) DeBERTa-v3-NLI Phase A (attribution/safety) + 3-tag governance on turn
        2) DeBERTa-v3-NLI Phase B (volatility/intent) ONLY on kept clauses
        3) BGE-M3 embeddings + Task centroid routing
        """
        import numpy as np

        if not clauses:
            return {
                "phase_a_scores": [],
                "phase_b_scores": {},
                "governance_scores": [0.0, 0.0, 0.0],
                "routed_tasks": {},
                "clause_embeddings": {},
                "turn_embedding": [],
                "nli_ms": 0.0,
                "route_ms": 0.0,
            }

        # 1. Phase A DeBERTa-v3-NLI + write-time governance tags
        t_nli = perf_counter()
        premises_a = list(clauses) + ([turn_text] if len(clauses) > 1 else [])
        phase_a = self._run_nli_matrix(premises_a, phase_a_hypotheses)
        gov_scores = self._run_nli_matrix([turn_text[:900]], list(DEFAULT_GOV_HYPOTHESES))[0]

        kept_indices: list[int] = []
        for idx, _ in enumerate(clauses):
            sc = phase_a[idx]
            if len(sc) >= 3 and (sc[1] >= nli_other_thr or sc[2] >= nli_hyp_thr):
                continue
            kept_indices.append(idx)

        # 2. Phase B DeBERTa-v3-NLI (volatility + intent) ONLY on kept clauses
        phase_b_by_idx: dict[str, list[float]] = {}
        if kept_indices and phase_b_hypotheses:
            kept_texts = [clauses[i] for i in kept_indices]
            pb_mat = self._run_nli_matrix(kept_texts, phase_b_hypotheses)
            for idx, row in zip(kept_indices, pb_mat):
                phase_b_by_idx[str(idx)] = row
        nli_ms = (perf_counter() - t_nli) * 1000.0

        # 3. BGE-M3 Embeddings + TaskFrame centroid routing
        t_route = perf_counter()
        turn_emb: list[float] = []
        clause_embs: dict[str, list[float]] = {}
        routed_tasks: dict[str, dict[str, Any]] = {}

        kept_clause_texts = [clauses[i] for i in kept_indices]
        task_texts_to_embed: list[str] = []
        task_vecs: dict[str, np.ndarray] = {}
        for tc in task_catalog:
            tid = str(tc["task_id"])
            c_vec = tc.get("centroid")
            if c_vec:
                arr = np.asarray(c_vec, dtype=np.float32)
                nrm = float(np.linalg.norm(arr))
                task_vecs[tid] = arr / nrm if nrm > 0 else arr
            else:
                task_texts_to_embed.append(str(tc.get("text") or tid))

        uniq_texts = list(dict.fromkeys([turn_text] + kept_clause_texts + task_texts_to_embed))
        vecs = self.embedder.encode(
            [s[:2000] for s in uniq_texts],
            batch_size=16,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        vec_map = {t: np.asarray(v, dtype=np.float32) for t, v in zip(uniq_texts, vecs)}
        turn_emb = vec_map[turn_text].tolist()

        for tc in task_catalog:
            tid = str(tc["task_id"])
            if tid not in task_vecs:
                task_vecs[tid] = vec_map[str(tc.get("text") or tid)]

        for idx in kept_indices:
            ct = clauses[idx]
            cvec = vec_map[ct]
            clause_embs[str(idx)] = cvec.tolist()
            best_tid = None
            best_sim = -1.0
            for tc in task_catalog:
                tid = str(tc["task_id"])
                sim = float(np.dot(cvec, task_vecs[tid]))
                if sim > best_sim:
                    best_sim = sim
                    best_tid = tid
            routed_tasks[str(idx)] = {
                "task_id": best_tid if best_sim >= task_route_thr else None,
                "similarity": round(best_sim, 4),
            }
        route_ms = (perf_counter() - t_route) * 1000.0

        return {
            "phase_a_scores": phase_a,
            "phase_b_scores": phase_b_by_idx,
            "governance_scores": [float(x) for x in gov_scores],
            "routed_tasks": routed_tasks,
            "clause_embeddings": clause_embs,
            "turn_embedding": turn_emb,
            "nli_ms": nli_ms,
            "route_ms": route_ms,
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
    """Query-time Reader LLM ONLY (Qwen/Qwen2.5-7B-Instruct with prefix caching enabled)."""
    subprocess.Popen(
        [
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
    )


@app.function(
    gpu="A100-80GB",
    image=vllm_image,
    volumes={HF_CACHE_DIR: hf_volume},
    scaledown_window=300,
    timeout=1200,
    max_containers=2,
)
@modal.concurrent(max_inputs=24)
@modal.web_server(port=8000, startup_timeout=600)
def qwen_reader_32b() -> None:
    """Query-time 32B Reader & Judge LLM (Qwen/Qwen2.5-32B-Instruct with prefix caching)."""
    subprocess.Popen(
        [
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
            "16384",
            "--gpu-memory-utilization",
            "0.92",
            "--enable-prefix-caching",
            "--served-model-name",
            "Qwen/Qwen2.5-32B-Instruct",
        ]
    )
