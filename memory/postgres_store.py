"""PostgreSQL-backed key-value MemoryStore for TriGate-MCP.

Stores scoped memories in normalized relational key-value tables keyed by
(namespace, user_id, account_id, scope_level, scope_id, param_key) with
JSONB values and atomic transactional synchronization.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import json
import math
from typing import Any

from core.models import Context, Memory, Policy, Scope
from memory.memory_store import MemoryStore

_ACCOUNT_INDEPENDENT = "__ACCOUNT_INDEPENDENT__"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS trigate_store_meta (
    namespace TEXT PRIMARY KEY,
    revision BIGINT NOT NULL DEFAULT 0,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS trigate_memory_kv (
    namespace TEXT NOT NULL,
    user_id TEXT NOT NULL,
    account_id TEXT NOT NULL,
    scope_level TEXT NOT NULL CHECK (scope_level IN ('persistent', 'session', 'task')),
    scope_id TEXT NOT NULL,
    param_key TEXT NOT NULL,
    value_json JSONB NOT NULL,
    timestamp DOUBLE PRECISION NOT NULL,
    confidence DOUBLE PRECISION NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    source TEXT NOT NULL,
    active BOOLEAN NOT NULL DEFAULT TRUE,
    expires_at DOUBLE PRECISION NOT NULL,
    in_conflict BOOLEAN NOT NULL DEFAULT FALSE,
    reuse_timestamps JSONB NOT NULL DEFAULT '[]'::jsonb,
    last_reuse DOUBLE PRECISION,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (namespace, user_id, account_id, scope_level, scope_id, param_key)
);

CREATE INDEX IF NOT EXISTS idx_trigate_kv_user_active
    ON trigate_memory_kv (namespace, user_id, account_id, active);

CREATE INDEX IF NOT EXISTS idx_trigate_kv_param_key
    ON trigate_memory_kv (namespace, param_key);
"""


def _encode_account(account: str | None) -> str:
    return _ACCOUNT_INDEPENDENT if account is None else account


def _decode_account(account_id: str) -> str | None:
    return None if account_id == _ACCOUNT_INDEPENDENT else account_id


def _scope_cols(scope: Scope) -> tuple[str, str, str, str]:
    return (scope.user, _encode_account(scope.account), scope.level, scope.identifier)


class PostgresMemoryStore(MemoryStore):
    """ACID PostgreSQL key-value store implementing the MemoryStore contract.

    Drop-in replacement for in-memory ``MemoryStore`` in ``TriGateEngine``.
    Maintains an in-memory mirror synchronized transactionally to PostgreSQL
    on every write and at the end of ``TriGateEngine.process()`` /
    ``mark_validated_reuse()`` (via ``_sync()``), ensuring conflict flags,
    reuse ledgers, and exception rollbacks stay consistent in Postgres.
    """

    def __init__(self, dsn: str, *, namespace: str = "default", autocommit_schema: bool = True):
        super().__init__()
        import psycopg

        self._psycopg = psycopg
        self.dsn = dsn
        self.namespace = namespace
        self._conn = psycopg.connect(dsn, autocommit=False)
        if autocommit_schema:
            self.ensure_schema()
        self.reload()

    def ensure_schema(self) -> None:
        with self._lock:
            with self._conn.cursor() as cur:
                cur.execute(SCHEMA_SQL)
                cur.execute(
                    """
                    INSERT INTO trigate_store_meta (namespace, revision)
                    VALUES (%s, 0)
                    ON CONFLICT (namespace) DO NOTHING
                    """,
                    (self.namespace,),
                )
            self._conn.commit()

    def reload(self) -> None:
        """Load the current namespace snapshot from PostgreSQL into memory."""
        with self._lock:
            self._records.clear()
            self._reuse = defaultdict(list)
            self._last_reuse.clear()
            self._conflicts.clear()
            with self._conn.cursor() as cur:
                cur.execute(
                    "SELECT revision FROM trigate_store_meta WHERE namespace = %s",
                    (self.namespace,),
                )
                row = cur.fetchone()
                self.revision = int(row[0]) if row else 0

                cur.execute(
                    """
                    SELECT user_id, account_id, scope_level, scope_id, param_key,
                           value_json, timestamp, confidence, source, active,
                           expires_at, in_conflict, reuse_timestamps, last_reuse
                    FROM trigate_memory_kv
                    WHERE namespace = %s
                    """,
                    (self.namespace,),
                )
                for (
                    user_id,
                    account_id,
                    scope_level,
                    scope_id,
                    param_key,
                    value_json,
                    ts,
                    conf,
                    source,
                    active,
                    expires_at,
                    in_conflict,
                    reuse_ts,
                    last_reuse,
                ) in cur.fetchall():
                    scope = Scope(user_id, _decode_account(account_id), scope_level, scope_id)
                    mem = Memory(
                        key=param_key,
                        value=value_json,
                        scope=scope,
                        timestamp=float(ts),
                        confidence=float(conf),
                        source=source,
                        active=bool(active),
                        expires_at=float(expires_at),
                    )
                    ident = mem.identity
                    self._records[ident] = mem
                    if in_conflict:
                        self._conflicts.add(ident)
                    if reuse_ts:
                        self._reuse[ident] = [float(x) for x in reuse_ts]
                    if last_reuse is not None:
                        self._last_reuse[ident] = float(last_reuse)

    def _put(self, m: Memory, reset_reuse: bool = False) -> None:
        super()._put(m, reset_reuse=reset_reuse)

    def _delete(self, identity: tuple[str, Scope]) -> None:
        super()._delete(identity)

    def _sync(self) -> None:
        """Atomically persist the full namespace state (records, conflicts, reuse, revision)."""
        with self._lock:
            with self._conn.cursor() as cur:
                # Upsert all current records in this namespace.
                live_keys: set[tuple[str, str, str, str, str]] = set()
                for ident, mem in self._records.items():
                    user_id, account_id, scope_level, scope_id = _scope_cols(mem.scope)
                    live_keys.add((user_id, account_id, scope_level, scope_id, mem.key))
                    expires_val = float("inf") if math.isinf(mem.expires_at) else float(mem.expires_at)
                    reuse_list = self._reuse.get(ident, [])
                    last_reuse = self._last_reuse.get(ident)
                    cur.execute(
                        """
                        INSERT INTO trigate_memory_kv (
                            namespace, user_id, account_id, scope_level, scope_id, param_key,
                            value_json, timestamp, confidence, source, active, expires_at,
                            in_conflict, reuse_timestamps, last_reuse, updated_at
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, NOW())
                        ON CONFLICT (namespace, user_id, account_id, scope_level, scope_id, param_key)
                        DO UPDATE SET
                            value_json = EXCLUDED.value_json,
                            timestamp = EXCLUDED.timestamp,
                            confidence = EXCLUDED.confidence,
                            source = EXCLUDED.source,
                            active = EXCLUDED.active,
                            expires_at = EXCLUDED.expires_at,
                            in_conflict = EXCLUDED.in_conflict,
                            reuse_timestamps = EXCLUDED.reuse_timestamps,
                            last_reuse = EXCLUDED.last_reuse,
                            updated_at = NOW()
                        """,
                        (
                            self.namespace,
                            user_id,
                            account_id,
                            scope_level,
                            scope_id,
                            mem.key,
                            json.dumps(mem.value, ensure_ascii=False, allow_nan=False),
                            float(mem.timestamp),
                            float(mem.confidence),
                            mem.source,
                            bool(mem.active),
                            expires_val,
                            ident in self._conflicts,
                            json.dumps(reuse_list),
                            float(last_reuse) if last_reuse is not None else None,
                        ),
                    )

                # Delete rows that were removed in memory (e.g. FG Delete or rollback).
                cur.execute(
                    """
                    SELECT user_id, account_id, scope_level, scope_id, param_key
                    FROM trigate_memory_kv
                    WHERE namespace = %s
                    """,
                    (self.namespace,),
                )
                for row_key in cur.fetchall():
                    if row_key not in live_keys:
                        cur.execute(
                            """
                            DELETE FROM trigate_memory_kv
                            WHERE namespace = %s
                              AND user_id = %s
                              AND account_id = %s
                              AND scope_level = %s
                              AND scope_id = %s
                              AND param_key = %s
                            """,
                            (self.namespace, *row_key),
                        )

                cur.execute(
                    """
                    INSERT INTO trigate_store_meta (namespace, revision, updated_at)
                    VALUES (%s, %s, NOW())
                    ON CONFLICT (namespace) DO UPDATE SET
                        revision = EXCLUDED.revision,
                        updated_at = NOW()
                    """,
                    (self.namespace, int(self.revision)),
                )
            self._conn.commit()

    def fetch_all_kv(self) -> list[dict[str, Any]]:
        """Direct SQL read of all key-value rows stored in Postgres for this namespace."""
        with self._lock:
            with self._conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT param_key, value_json, user_id, account_id, scope_level,
                           scope_id, active, confidence, source, timestamp, in_conflict
                    FROM trigate_memory_kv
                    WHERE namespace = %s
                    ORDER BY scope_level, param_key
                    """,
                    (self.namespace,),
                )
                cols = [d[0] for d in cur.description]
                return [dict(zip(cols, row)) for row in cur.fetchall()]

    def clear_namespace(self) -> None:
        """Delete all rows in this namespace both in Postgres and in memory."""
        with self._lock:
            self._records.clear()
            self._reuse = defaultdict(list)
            self._last_reuse.clear()
            self._conflicts.clear()
            self.revision = 0
            with self._conn.cursor() as cur:
                cur.execute("DELETE FROM trigate_memory_kv WHERE namespace = %s", (self.namespace,))
                cur.execute(
                    """
                    INSERT INTO trigate_store_meta (namespace, revision, updated_at)
                    VALUES (%s, 0, NOW())
                    ON CONFLICT (namespace) DO UPDATE SET revision = 0, updated_at = NOW()
                    """,
                    (self.namespace,),
                )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            if not self._conn.closed:
                self._conn.close()
