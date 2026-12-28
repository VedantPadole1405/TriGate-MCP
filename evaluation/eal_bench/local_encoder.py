"""Local, Modal-free 2-encoder backend mirroring PersistentEncoderService.

Loads:
  1. ``BAAI/bge-m3`` in FP16 (dense L2-normalized embeddings for routing/RAG)
  2. ``MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`` strictly in FP32
     (NEVER call ``.half()`` on DeBERTa).

Zero ``modal`` imports. Does NOT import ``trigate_persistent.modal_encoder``.
"""
from __future__ import annotations

from time import perf_counter
from typing import Any, Sequence

import numpy as np

from trigate_persistent.encoder import (
    GOVERNANCE_HYPOTHESES,
    PHASE_B_HYPOTHESES,
    PersistentSurfaceEncoder,
)
from trigate_persistent.text_utils import (
    H_CHAT,
    H_HYP,
    H_OTHER,
    PHASE_A_HYPOTHESES,
)

DEFAULT_EMBED_MODEL = "BAAI/bge-m3"
DEFAULT_NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"


class LocalPersistentEncoder:
    """In-process BGE-M3 (FP16) + DeBERTa-v3-NLI (FP32) encoder compatible with
    ``PersistentSurfaceEncoder(fused_rpc_fn=encoder.analyze_turn_fused)``.
    """

    def __init__(
        self,
        embed_model_name: str = DEFAULT_EMBED_MODEL,
        nli_model_name: str = DEFAULT_NLI_MODEL,
        *,
        device: str | None = None,
        lazy: bool = True,
    ) -> None:
        self.embed_model_name = embed_model_name
        self.nli_model_name = nli_model_name
        self._requested_device = device
        self.device: str | None = None

        self.embed_dtype = "float16"
        self.nli_dtype = "float32"

        self.embedder: Any = None
        self.embed_tokenizer: Any = None
        self.embed_backbone: Any = None
        self._use_sentence_transformers = False

        self.nli_tokenizer: Any = None
        self.nli_model: Any = None
        self.entail_idx: int = 0
        self._loaded = False

        if not lazy:
            self.load()

    def load(self) -> None:
        """Lazily load BGE-M3 (FP16) and DeBERTa-v3-NLI (FP32)."""
        if self._loaded:
            return

        import torch
        from transformers import (
            AutoModel,
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        self.device = self._requested_device or ("cuda" if torch.cuda.is_available() else "cpu")

        # 1. Load BGE-M3 in FP16 (with AutoModel CLS-pooling fallback if SentenceTransformer import fails)
        st_loaded = False
        try:
            from sentence_transformers import SentenceTransformer

            embedder = SentenceTransformer(self.embed_model_name, device=self.device)
            embedder.max_seq_length = 512
            if self.device == "cuda":
                embedder.half()
            self.embedder = embedder
            self._use_sentence_transformers = True
            st_loaded = True
        except Exception:
            st_loaded = False

        if not st_loaded:
            self.embed_tokenizer = AutoTokenizer.from_pretrained(self.embed_model_name)
            try:
                backbone = AutoModel.from_pretrained(
                    self.embed_model_name,
                    torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                )
            except TypeError:
                backbone = AutoModel.from_pretrained(self.embed_model_name)
            if self.device == "cuda":
                backbone = backbone.half()
            backbone.to(self.device)
            backbone.eval()
            self.embed_backbone = backbone
            self._use_sentence_transformers = False

        self.embed_dtype = "float16"

        # 2. Load DeBERTa-v3-NLI strictly in FP32 (never call .half() on DeBERTa!)
        self.nli_tokenizer = AutoTokenizer.from_pretrained(self.nli_model_name)
        try:
            nli_model = AutoModelForSequenceClassification.from_pretrained(
                self.nli_model_name,
                torch_dtype=torch.float32,
            )
        except TypeError:
            nli_model = AutoModelForSequenceClassification.from_pretrained(self.nli_model_name)
        nli_model = nli_model.float()
        nli_model.to(self.device)
        nli_model.eval()
        self.nli_model = nli_model
        self.nli_dtype = "float32"

        id2label = getattr(self.nli_model.config, "id2label", {}) or {}
        self.entail_idx = 0
        for idx, lbl in id2label.items():
            if "entail" in str(lbl).lower():
                self.entail_idx = int(idx)
                break

        self._loaded = True

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Encode texts into L2-normalized float32 embeddings (stored/transported via FP16)."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        self._ensure_loaded()
        clipped = [str(s)[:2000] for s in texts]

        if self._use_sentence_transformers and self.embedder is not None:
            vecs = self.embedder.encode(
                clipped,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            arr = np.asarray(vecs, dtype=np.float16).astype(np.float32)
        else:
            import torch

            rows: list[np.ndarray] = []
            with torch.no_grad():
                for start in range(0, len(clipped), batch_size):
                    batch = clipped[start : start + batch_size]
                    enc = self.embed_tokenizer(
                        batch,
                        padding=True,
                        truncation=True,
                        max_length=512,
                        return_tensors="pt",
                    ).to(self.device)
                    out = self.embed_backbone(**enc)
                    cls_vecs = out.last_hidden_state[:, 0].float()
                    cls_vecs = torch.nn.functional.normalize(cls_vecs, p=2, dim=-1)
                    rows.append(cls_vecs.cpu().to(torch.float16).float().numpy())
            arr = np.concatenate(rows, axis=0).astype(np.float32)

        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms > 0.0, norms, 1.0)
        return arr / norms

    def score_nli_matrix(
        self,
        premises: Sequence[str],
        hypotheses: Sequence[str],
        batch_size: int = 64,
        max_length: int = 384,
    ) -> list[list[float]]:
        """Run FP32 DeBERTa-v3-NLI on the Cartesian product of premises x hypotheses."""
        if not premises or not hypotheses:
            return []

        self._ensure_loaded()
        import torch

        pair_p: list[str] = []
        pair_h: list[str] = []
        for p in premises:
            p_clip = str(p)[:1000]
            for h in hypotheses:
                pair_p.append(p_clip)
                pair_h.append(str(h))

        probs_all: list[float] = []
        with torch.no_grad():
            for start in range(0, len(pair_p), batch_size):
                enc = self.nli_tokenizer(
                    pair_p[start : start + batch_size],
                    pair_h[start : start + batch_size],
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.nli_model(**enc).logits.float()
                probs = torch.softmax(logits, dim=-1)[:, self.entail_idx]
                probs_all.extend(probs.cpu().tolist())

        n_h = len(hypotheses)
        return [probs_all[i * n_h : (i + 1) * n_h] for i in range(len(premises))]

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
        """Mirror ``PersistentEncoderService.analyze_turn_fused`` contract locally.

        Returns exact keys:
          ``phase_a_scores``, ``phase_b_scores``, ``governance_scores``,
          ``routed_tasks``, ``clause_embeddings``, ``turn_embedding``,
          ``nli_ms``, ``route_ms``.
        """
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

        # 1. Phase A DeBERTa-v3-NLI + 3-tag write-time governance on turn (FP32)
        t_nli = perf_counter()
        premises_a = list(clauses) + ([turn_text] if len(clauses) > 1 else [])
        phase_a = self.score_nli_matrix(premises_a, phase_a_hypotheses) if phase_a_hypotheses else []
        gov_scores = self.score_nli_matrix([turn_text[:900]], list(GOVERNANCE_HYPOTHESES))[0]

        if phase_a_hypotheses:
            kept_indices: list[int] = []
            for idx, _ in enumerate(clauses):
                sc = phase_a[idx]
                if len(sc) >= 3 and (sc[H_OTHER] >= nli_other_thr or sc[H_HYP] >= nli_hyp_thr):
                    continue
                kept_indices.append(idx)
        else:
            kept_indices = list(range(len(clauses)))

        # 2. Phase B DeBERTa-v3-NLI ONLY on kept clauses
        phase_b_by_idx: dict[str, list[float]] = {}
        if kept_indices and phase_b_hypotheses:
            kept_texts = [clauses[i] for i in kept_indices]
            pb_mat = self.score_nli_matrix(kept_texts, phase_b_hypotheses)
            for idx, row in zip(kept_indices, pb_mat):
                phase_b_by_idx[str(idx)] = [float(x) for x in row]
        nli_ms = (perf_counter() - t_nli) * 1000.0

        # 3. BGE-M3 embeddings + TaskFrame centroid routing
        t_route = perf_counter()
        kept_clause_texts = [clauses[i] for i in kept_indices]
        task_texts_to_embed: list[str] = []
        task_vecs: dict[str, np.ndarray] = {}
        for tc in task_catalog:
            tid = str(tc["task_id"])
            c_vec = tc.get("centroid")
            if c_vec:
                arr = np.asarray(c_vec, dtype=np.float32)
                nrm = float(np.linalg.norm(arr))
                task_vecs[tid] = arr / nrm if nrm > 0.0 else arr
            else:
                task_texts_to_embed.append(str(tc.get("text") or tid))

        uniq_texts = list(dict.fromkeys([turn_text] + kept_clause_texts + task_texts_to_embed))
        vecs = self.embed_texts(uniq_texts, batch_size=16)
        vec_map = {t: np.asarray(vecs[i], dtype=np.float32) for i, t in enumerate(uniq_texts)}
        turn_emb = vec_map[turn_text].tolist()

        for tc in task_catalog:
            tid = str(tc["task_id"])
            if tid not in task_vecs:
                task_vecs[tid] = vec_map[str(tc.get("text") or tid)]

        clause_embs: dict[str, list[float]] = {}
        routed_tasks: dict[str, dict[str, Any]] = {}
        for idx in kept_indices:
            ct = clauses[idx]
            cvec = vec_map[ct]
            clause_embs[str(idx)] = cvec.tolist()
            best_tid: str | None = None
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
            "phase_a_scores": [[float(x) for x in row] for row in phase_a],
            "phase_b_scores": phase_b_by_idx,
            "governance_scores": [float(x) for x in gov_scores],
            "routed_tasks": routed_tasks,
            "clause_embeddings": clause_embs,
            "turn_embedding": [float(x) for x in turn_emb],
            "nli_ms": nli_ms,
            "route_ms": route_ms,
        }


def build_surface_encoder(
    local_encoder: LocalPersistentEncoder,
    **kwargs: Any,
) -> PersistentSurfaceEncoder:
    """Attach a ``LocalPersistentEncoder`` to ``PersistentSurfaceEncoder``."""
    return PersistentSurfaceEncoder(fused_rpc_fn=local_encoder.analyze_turn_fused, **kwargs)


__all__ = [
    "DEFAULT_EMBED_MODEL",
    "DEFAULT_NLI_MODEL",
    "GOVERNANCE_HYPOTHESES",
    "H_CHAT",
    "PHASE_A_HYPOTHESES",
    "PHASE_B_HYPOTHESES",
    "LocalPersistentEncoder",
    "build_surface_encoder",
]
