"""Tests for SQLite store atomicity, concurrency, restart recovery, and version checks."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

import numpy as np
import pytest

from core.similarity import l2_normalize
from service.store import DuplicateNameError, IncompatibleStoreError, TargetStore
from service.validation import decode_and_sanitize_image
from tests.conftest import make_image_bytes


def _sanitized(seed: int):
    return decode_and_sanitize_image(
        make_image_bytes((40 * seed % 255, 80, 160), noise_seed=seed), field="images"
    )


def _unit_vecs(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return l2_normalize(rng.standard_normal((n, 512)).astype(np.float32))


def test_enrol_atomicity_rollback_on_image_3_of_5(tmp_path: Path, monkeypatch):
    store = TargetStore(tmp_path / "cv3.db", model_version="v1", dim=512)
    store.initialize()

    # Baseline 1 valid target first.
    store.enrol_target(
        name="Alpha",
        name_key="alpha",
        images=[_sanitized(1)],
        embeddings=_unit_vecs(1, 1),
    )
    snap_before = store.snapshot()
    assert snap_before.target_count == 1
    assert snap_before.image_count == 1

    # Inject failure on image 3 of 5.
    orig_insert = store._insert_single_image
    calls = {"n": 0}

    def failing_insert(conn, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("injected disk fault on image 3")
        return orig_insert(conn, **kwargs)

    monkeypatch.setattr(store, "_insert_single_image", failing_insert)

    with pytest.raises(RuntimeError, match="injected disk fault"):
        store.enrol_target(
            name="Beta",
            name_key="beta",
            images=[_sanitized(i) for i in range(2, 7)],
            embeddings=_unit_vecs(5, 2),
        )

    # Snapshot and DB must be completely unchanged.
    snap_after = store.snapshot()
    assert snap_after.target_count == 1
    assert snap_after.image_count == 1
    assert snap_after.target_names == snap_before.target_names

    conn = sqlite3.connect(str(tmp_path / "cv3.db"))
    assert conn.execute("SELECT COUNT(*) FROM targets;").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM images;").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM vectors;").fetchone()[0] == 1
    conn.close()


def test_concurrent_duplicate_name_and_read_during_write(tmp_path: Path):
    store = TargetStore(tmp_path / "cv3.db", model_version="v1", dim=512)
    store.initialize()

    results: list[str] = []
    errors: list[Exception] = []
    barrier = threading.Barrier(2)

    def worker(seed: int):
        barrier.wait()
        try:
            tid, _ = store.enrol_target(
                name="Blue Mug",
                name_key="blue mug",
                images=[_sanitized(seed)],
                embeddings=_unit_vecs(1, seed),
            )
            results.append(tid)
        except DuplicateNameError as exc:
            errors.append(exc)

    t1 = threading.Thread(target=worker, args=(10,))
    t2 = threading.Thread(target=worker, args=(11,))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert len(results) == 1
    assert len(errors) == 1

    # Read during write always observes consistent complete snapshot.
    stop = threading.Event()
    inconsistencies = []

    def reader():
        while not stop.is_set():
            snap = store.snapshot()
            if snap.matrix.shape[0] != len(snap.image_ids) or snap.image_count != len(snap.target_ids):
                inconsistencies.append("mismatch")

    rt = threading.Thread(target=reader)
    rt.start()
    for s in range(20, 26):
        store.enrol_target(
            name=f"Obj-{s}",
            name_key=f"obj-{s}",
            images=[_sanitized(s)],
            embeddings=_unit_vecs(1, s),
        )
    stop.set()
    rt.join()
    assert not inconsistencies


def test_restart_persistence_and_version_mismatch_rejection(tmp_path: Path):
    db = tmp_path / "cv3.db"
    store1 = TargetStore(db, model_version="v1", dim=512)
    store1.initialize()
    emb = _unit_vecs(2, 99)
    tid, count = store1.enrol_target(
        name="Thermos",
        name_key="thermos",
        images=[_sanitized(1), _sanitized(2)],
        embeddings=emb,
    )
    assert count == 2
    snap1 = store1.snapshot()

    # Reopen with same version -> exact bit-for-bit vector recovery keyed by image_id.
    store2 = TargetStore(db, model_version="v1", dim=512)
    snap2 = store2.initialize()
    assert snap2.target_count == 1
    assert snap2.image_count == 2
    assert snap2.target_names[tid] == "Thermos"
    assert set(snap2.image_ids) == set(snap1.image_ids)
    by_id_1 = {iid: snap1.matrix[i] for i, iid in enumerate(snap1.image_ids)}
    by_id_2 = {iid: snap2.matrix[i] for i, iid in enumerate(snap2.image_ids)}
    for iid in by_id_1:
        np.testing.assert_array_equal(by_id_2[iid], by_id_1[iid])

    # Reopen with incompatible version -> refuses to mix or drop!
    store_bad = TargetStore(db, model_version="v2-incompatible", dim=512)
    with pytest.raises(IncompatibleStoreError):
        store_bad.initialize()
    assert not store_bad.is_ready
