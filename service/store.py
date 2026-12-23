"""Durable SQLite WAL storage with schema migrations, strict version checks, and atomic writes."""

from __future__ import annotations

import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from service.config import EMBEDDING_DIM, SQLITE_BUSY_TIMEOUT_MS, VECTOR_BYTES
from service.index import SearchSnapshot
from service.validation import SanitizedImage

SCHEMA_REVISION = 1


class DuplicateNameError(Exception):
    """Raised when a target's case-folded NFC name already exists."""


class IncompatibleStoreError(Exception):
    """Raised when persisted vectors do not match the active model version/dim/norm."""


class TargetStore:
    """Single-writer SQLite WAL store paired with an atomic immutable SearchSnapshot."""

    def __init__(self, db_path: Path, model_version: str, dim: int = EMBEDDING_DIM) -> None:
        self.db_path = Path(db_path)
        self.model_version = str(model_version)
        self.dim = int(dim)
        self.expected_vec_bytes = self.dim * 4
        self._writer_lock = threading.Lock()
        self._snapshot: SearchSnapshot = SearchSnapshot.empty(self.model_version, self.dim)
        self._ready = False
        self._error: str | None = None

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def last_error(self) -> str | None:
        return self._error

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=SQLITE_BUSY_TIMEOUT_MS / 1000.0,
            isolation_level=None,  # explicit BEGIN IMMEDIATE / COMMIT / ROLLBACK
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute(f"PRAGMA busy_timeout = {SQLITE_BUSY_TIMEOUT_MS};")
        conn.execute("PRAGMA synchronous = FULL;")
        return conn

    def initialize(self) -> SearchSnapshot:
        """Migrate schema, verify every stored vector, and build initial snapshot."""
        with self._writer_lock:
            self._ready = False
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS schema_revisions (
                        revision INTEGER PRIMARY KEY,
                        applied_at TEXT NOT NULL
                    );
                    """
                )
                row = conn.execute(
                    "SELECT MAX(revision) AS rev FROM schema_revisions;"
                ).fetchone()
                cur_rev = int(row["rev"]) if row and row["rev"] is not None else 0
                if cur_rev < 1:
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS targets (
                            id TEXT PRIMARY KEY,
                            name TEXT NOT NULL,
                            name_key TEXT NOT NULL UNIQUE,
                            created_at TEXT NOT NULL
                        );
                        """
                    )
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS images (
                            id TEXT PRIMARY KEY,
                            target_id TEXT NOT NULL REFERENCES targets(id) ON DELETE CASCADE,
                            sha256 TEXT NOT NULL,
                            clean_image BLOB NOT NULL,
                            thumbnail BLOB NOT NULL
                        );
                        """
                    )
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS vectors (
                            image_id TEXT NOT NULL REFERENCES images(id) ON DELETE CASCADE,
                            version TEXT NOT NULL,
                            dim INTEGER NOT NULL,
                            embedding BLOB NOT NULL,
                            PRIMARY KEY(image_id, version)
                        );
                        """
                    )
                    conn.execute(
                        "INSERT INTO schema_revisions (revision, applied_at) VALUES (?, ?);",
                        (SCHEMA_REVISION, datetime.now(timezone.utc).isoformat()),
                    )
                conn.execute("COMMIT;")

                snapshot = self._load_snapshot_from_conn(conn)
                self._snapshot = snapshot
                self._ready = True
                self._error = None
                return snapshot
            except Exception as exc:
                try:
                    conn.execute("ROLLBACK;")
                except Exception:
                    pass
                self._ready = False
                self._error = str(exc)
                raise
            finally:
                conn.close()

    def _load_snapshot_from_conn(self, conn: sqlite3.Connection) -> SearchSnapshot:
        # Strict check: refuse incompatible vector versions instead of mixing/dropping!
        bad_versions = conn.execute(
            "SELECT DISTINCT version FROM vectors WHERE version != ?;",
            (self.model_version,),
        ).fetchall()
        if bad_versions:
            found = ", ".join(str(r["version"]) for r in bad_versions)
            raise IncompatibleStoreError(
                f"Stored vectors belong to incompatible model version(s): {found}. "
                f"Active model is {self.model_version}. Refusing to mix or drop records."
            )

        target_rows = conn.execute(
            "SELECT id, name FROM targets ORDER BY id ASC;"
        ).fetchall()
        target_names = {str(r["id"]): str(r["name"]) for r in target_rows}

        vec_rows = conn.execute(
            """
            SELECT i.id AS image_id, i.target_id AS target_id,
                   v.version AS version, v.dim AS dim, v.embedding AS embedding
            FROM images i
            LEFT JOIN vectors v ON v.image_id = i.id AND v.version = ?
            ORDER BY i.target_id ASC, i.id ASC;
            """,
            (self.model_version,),
        ).fetchall()

        if not vec_rows:
            return SearchSnapshot(
                model_version=self.model_version,
                matrix=np.empty((0, self.dim), dtype=np.float32),
                target_ids=(),
                image_ids=(),
                target_names=target_names,
                target_count=len(target_names),
                image_count=0,
            )

        vectors: list[np.ndarray] = []
        t_ids: list[str] = []
        i_ids: list[str] = []
        for row in vec_rows:
            if row["embedding"] is None or row["version"] is None:
                raise IncompatibleStoreError(
                    f"Image {row['image_id']} is missing embedding for version {self.model_version}."
                )
            dim = int(row["dim"])
            blob = bytes(row["embedding"])
            if dim != self.dim or len(blob) != self.expected_vec_bytes:
                raise IncompatibleStoreError(
                    f"Vector dimension/size mismatch for image {row['image_id']}: "
                    f"dim={dim}, bytes={len(blob)} (expected {self.dim}, {VECTOR_BYTES})."
                )
            arr = np.frombuffer(blob, dtype="<f4").astype(np.float32, copy=True)
            if not np.all(np.isfinite(arr)):
                raise IncompatibleStoreError(
                    f"Stored vector for image {row['image_id']} contains nonfinite values."
                )
            norm = float(np.linalg.norm(arr))
            if abs(norm - 1.0) > 1e-3:
                raise IncompatibleStoreError(
                    f"Stored vector for image {row['image_id']} is not unit-normalized (norm={norm:.5f})."
                )
            vectors.append(arr)
            t_ids.append(str(row["target_id"]))
            i_ids.append(str(row["image_id"]))

        matrix = np.ascontiguousarray(np.stack(vectors, axis=0), dtype=np.float32)
        return SearchSnapshot(
            model_version=self.model_version,
            matrix=matrix,
            target_ids=tuple(t_ids),
            image_ids=tuple(i_ids),
            target_names=target_names,
            target_count=len(target_names),
            image_count=len(i_ids),
        )

    def snapshot(self) -> SearchSnapshot:
        """Capture the current immutable search snapshot with zero lock contention."""
        return self._snapshot

    def reload_from_disk(self) -> SearchSnapshot:
        """Rebuild snapshot from SQLite after a post-commit error."""
        with self._writer_lock:
            conn = self._connect()
            try:
                snap = self._load_snapshot_from_conn(conn)
                self._snapshot = snap
                self._ready = True
                self._error = None
                return snap
            except Exception as exc:
                self._ready = False
                self._error = str(exc)
                raise
            finally:
                conn.close()

    def _insert_single_image(
        self,
        conn: sqlite3.Connection,
        *,
        image_id: str,
        target_id: str,
        sanitized: SanitizedImage,
        vec_bytes: bytes,
    ) -> None:
        """Isolated single-image insert helper (clean seam for atomicity fault tests)."""
        conn.execute(
            "INSERT INTO images (id, target_id, sha256, clean_image, thumbnail) VALUES (?, ?, ?, ?, ?);",
            (
                image_id,
                target_id,
                sanitized.raw_sha256,
                sanitized.clean_jpeg_bytes,
                sanitized.thumbnail_bytes,
            ),
        )
        conn.execute(
            "INSERT INTO vectors (image_id, version, dim, embedding) VALUES (?, ?, ?, ?);",
            (image_id, self.model_version, self.dim, vec_bytes),
        )

    def enrol_target(
        self,
        *,
        name: str,
        name_key: str,
        images: list[SanitizedImage],
        embeddings: np.ndarray,
    ) -> tuple[str, int]:
        """Atomically persist target, clean images, thumbnails, vectors, and publish snapshot."""
        if len(images) != embeddings.shape[0] or embeddings.shape[1] != self.dim:
            raise ValueError("Embeddings shape does not match uploaded images.")

        target_id = str(uuid.uuid4())
        image_ids = [str(uuid.uuid4()) for _ in images]
        now_iso = datetime.now(timezone.utc).isoformat()
        vec_blobs = [
            np.asarray(embeddings[i], dtype="<f4").tobytes() for i in range(len(images))
        ]
        for b in vec_blobs:
            if len(b) != self.expected_vec_bytes:
                raise ValueError("Serialized vector byte length mismatch.")

        with self._writer_lock:
            if not self._ready:
                raise RuntimeError("Store is not ready for writes.")
            # Prepare next immutable snapshot before commit.
            next_snapshot = self._snapshot.with_added_target(
                target_id=target_id,
                target_name=name,
                image_ids=image_ids,
                embeddings=embeddings,
            )
            conn = self._connect()
            committed = False
            try:
                conn.execute("BEGIN IMMEDIATE;")
                conn.execute(
                    "INSERT INTO targets (id, name, name_key, created_at) VALUES (?, ?, ?, ?);",
                    (target_id, name, name_key, now_iso),
                )
                for idx, sanitized in enumerate(images):
                    self._insert_single_image(
                        conn,
                        image_id=image_ids[idx],
                        target_id=target_id,
                        sanitized=sanitized,
                        vec_bytes=vec_blobs[idx],
                    )
                conn.execute("COMMIT;")
                committed = True
            except sqlite3.IntegrityError as exc:
                try:
                    conn.execute("ROLLBACK;")
                except Exception:
                    pass
                msg = str(exc).lower()
                if "name_key" in msg or "unique" in msg:
                    raise DuplicateNameError(
                        f"A target named '{name}' is already enrolled."
                    ) from exc
                raise
            except Exception:
                try:
                    conn.execute("ROLLBACK;")
                except Exception:
                    pass
                raise
            finally:
                conn.close()

            if committed:
                try:
                    self._snapshot = next_snapshot
                except Exception as exc:
                    self._ready = False
                    self._error = str(exc)
                    raise

        return target_id, len(image_ids)

    def get_thumbnail(self, image_id: str) -> bytes | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT thumbnail FROM images WHERE id = ?;", (image_id,)
            ).fetchone()
            return bytes(row["thumbnail"]) if row is not None else None
        finally:
            conn.close()
