from time import perf_counter
from pathlib import Path

import modal
import numpy as np

from trigate_persistent.encoder import PersistentSurfaceEncoder
from trigate_persistent.sidecar import TriGatePersistentSidecar
from trigate_persistent.store import TwoFrameMemoryStore


class PersistentMemoryAdapter:

    def __init__(self, case_dir, tools):
        case_dir = Path(case_dir)
        case_dir.mkdir(parents=True, exist_ok=True)

        self.service = modal.Cls.from_name(
            "trigate-persistent-gpu",
            "PersistentEncoderService"
        )()

        self.store = TwoFrameMemoryStore(
            case_dir / "persistent_memory.sqlite"
        )

        self.encoder = PersistentSurfaceEncoder(
            fused_rpc_fn=self.service.analyze_turn_fused.remote
        )

        self.sidecar = TriGatePersistentSidecar(
            store=self.store,
            encoder=self.encoder
        )

        self.tools = tools

    def ingest(self, text, index):
        result = self.sidecar.on_user_message(
            text,
            role="user",
            session_id="apollo",
            store_episode=True,
            now=float(index + 1)
        )

        self.sidecar.on_turn_complete(
            now=float(index + 1)
        )

        return result

    def retrieve(self, query, index):
        result = self.sidecar.on_user_message(
            query,
            role="user",
            session_id="apollo",
            store_episode=False,
            retrieve_top_k=10,
            now=float(index + 1)
        )

        return result.late_context_block

    def close(self):
        self.store.close()
