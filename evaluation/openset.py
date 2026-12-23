"""Seeded open-set identification episode builder, scorer, and bootstrap CIs.

Guide 01 §6.B:
- Calibration (120 IDs, seed 43): pick 1 probe camera per PID from sorted available cameras.
  Hide 1/3 of eligible IDs (normally 40) as strangers. Enrol up to k views (primary k=3,
  sensitivity k=1,5) from non-probe pool preferring diverse cameras, excluding probe camera.
- Official open test (750 positive IDs, seed 44): hide 250 as strangers, retain 500.
  Keep all official positive queries. Per query camera, build gallery of up to k views per
  retained positive PID from other cameras. Omit -1 and 0000 in this named-target experiment.
- Matched-size test: preselected subset of retained IDs equal to calibration gallery size per
  camera, keeping all hidden probes and only enrolled known probes.
- Four metrics with per-search denominators; known rates MUST sum to 100%.
- 1,000-rep identity-level bootstrap separately for known & unknown probes for 95% CIs.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from core.similarity import cosine_distance_vector, rank_unique_targets
from training.dataset import MarketRecord


@dataclass(frozen=True)
class ProbeItem:
    filename: str
    pid: int
    camera: int
    is_stranger: bool


@dataclass(frozen=True)
class GalleryItem:
    filename: str
    pid: int
    camera: int


@dataclass
class OpenSetEpisode:
    """Self-contained episode definition shared identically across both models."""

    name: str
    seed: int
    views_per_target: int
    eligible_pids: list[int]
    excluded_pids: list[int]
    hidden_pids: list[int]
    retained_pids: list[int]
    probes: list[ProbeItem]
    excluded_known_probes: list[str]
    galleries_by_cam: dict[int, list[GalleryItem]]
    audit: dict[str, Any]


@dataclass(frozen=True)
class ScoredProbe:
    filename: str
    true_pid: int
    probe_cam: int
    is_stranger: bool
    nearest_target_id: str | None
    nearest_distance: float | None


def _select_diverse_views(
    records: list[MarketRecord],
    max_views: int,
    rng: np.random.Generator,
) -> list[MarketRecord]:
    """Select up to max_views distinct images preferring distinct cameras deterministically."""
    if max_views <= 0 or not records:
        return []
    by_cam: dict[int, list[MarketRecord]] = defaultdict(list)
    for rec in sorted(records, key=lambda r: r.filename):
        by_cam[rec.camera].append(rec)

    cams = sorted(by_cam.keys())
    cam_order = [cams[i] for i in rng.permutation(len(cams)).tolist()]

    # Shuffle within each camera deterministically.
    shuffled_by_cam: dict[int, list[MarketRecord]] = {}
    for c in cams:
        pool = by_cam[c]
        perm = rng.permutation(len(pool)).tolist()
        shuffled_by_cam[c] = [pool[i] for i in perm]

    chosen: list[MarketRecord] = []
    # Round-robin across cameras so diverse cameras are always preferred first.
    depth = 0
    while len(chosen) < max_views:
        added_any = False
        for c in cam_order:
            pool = shuffled_by_cam[c]
            if depth < len(pool):
                chosen.append(pool[depth])
                added_any = True
                if len(chosen) >= max_views:
                    break
        if not added_any:
            break
        depth += 1
    return sorted(chosen, key=lambda r: r.filename)


def build_calibration_episode(
    records: list[MarketRecord],
    *,
    views_per_target: int = 3,
    seed: int = 43,
) -> OpenSetEpisode:
    """Build deterministic calibration open-set episode on the 120 calibration IDs."""
    rng = np.random.default_rng(seed)
    by_pid: dict[int, list[MarketRecord]] = defaultdict(list)
    for rec in sorted(records, key=lambda r: r.filename):
        if rec.pid > 0:
            by_pid[rec.pid].append(rec)

    eligible_pids: list[int] = []
    excluded_pids: list[int] = []
    probe_cam_by_pid: dict[int, int] = {}
    pool_by_pid: dict[int, list[MarketRecord]] = {}
    probes_raw: list[MarketRecord] = []

    for pid in sorted(by_pid):
        cams = sorted({r.camera for r in by_pid[pid]})
        if len(cams) < 2:
            excluded_pids.append(pid)
            continue
        eligible_pids.append(pid)
        chosen_cam = int(cams[int(rng.integers(0, len(cams)))])
        probe_cam_by_pid[pid] = chosen_cam
        for rec in by_pid[pid]:
            if rec.camera == chosen_cam:
                probes_raw.append(rec)
            else:
                pool_by_pid.setdefault(pid, []).append(rec)

    # Hide one third of eligible IDs (normally 40 of 120) as strangers.
    n_hide = len(eligible_pids) // 3
    perm = rng.permutation(len(eligible_pids)).tolist()
    hidden_set = {eligible_pids[i] for i in perm[:n_hide]}
    hidden_pids = sorted(hidden_set)
    retained_pids = sorted(p for p in eligible_pids if p not in hidden_set)

    # Build camera-filtered galleries from each retained PID's non-probe pool,
    # excluding the current query camera (Guide 01 §6.B.3).
    probe_cams = sorted({r.camera for r in probes_raw})
    galleries_by_cam: dict[int, list[GalleryItem]] = {}
    cam_target_counts: dict[str, dict[str, int]] = {}

    for p_cam in probe_cams:
        cam_rng = np.random.default_rng(seed * 100 + p_cam)
        g_items: list[GalleryItem] = []
        enrolled_pids_here: set[int] = set()
        for pid in retained_pids:
            eligible_pool = [r for r in pool_by_pid.get(pid, []) if r.camera != p_cam]
            chosen = _select_diverse_views(eligible_pool, views_per_target, cam_rng)
            if chosen:
                enrolled_pids_here.add(pid)
                g_items.extend(
                    GalleryItem(filename=r.filename, pid=r.pid, camera=r.camera)
                    for r in chosen
                )
        galleries_by_cam[p_cam] = sorted(g_items, key=lambda g: g.filename)
        cam_target_counts[f"c{p_cam}"] = {
            "unique_targets": len(enrolled_pids_here),
            "gallery_images": len(g_items),
        }

    probes: list[ProbeItem] = []
    excluded_known_probes: list[str] = []
    enrolled_by_cam = {
        cam: {g.pid for g in items} for cam, items in galleries_by_cam.items()
    }
    for rec in sorted(probes_raw, key=lambda r: r.filename):
        is_stranger = rec.pid in hidden_set
        if not is_stranger and rec.pid not in enrolled_by_cam.get(rec.camera, set()):
            excluded_known_probes.append(rec.filename)
            continue
        probes.append(
            ProbeItem(
                filename=rec.filename,
                pid=rec.pid,
                camera=rec.camera,
                is_stranger=is_stranger,
            )
        )

    audit = {
        "eligible_pids": len(eligible_pids),
        "excluded_pids_insufficient_cams": len(excluded_pids),
        "hidden_stranger_pids": len(hidden_pids),
        "retained_known_pids": len(retained_pids),
        "stranger_probes": sum(1 for p in probes if p.is_stranger),
        "known_probes": sum(1 for p in probes if not p.is_stranger),
        "excluded_known_probes_no_eligible_gallery": len(excluded_known_probes),
        "gallery_counts_by_probe_cam": cam_target_counts,
    }
    return OpenSetEpisode(
        name=f"calibration_k{views_per_target}",
        seed=seed,
        views_per_target=views_per_target,
        eligible_pids=eligible_pids,
        excluded_pids=excluded_pids,
        hidden_pids=hidden_pids,
        retained_pids=retained_pids,
        probes=probes,
        excluded_known_probes=excluded_known_probes,
        galleries_by_cam=galleries_by_cam,
        audit=audit,
    )


def build_official_open_episode(
    query_records: list[MarketRecord],
    test_gallery_records: list[MarketRecord],
    *,
    views_per_target: int = 3,
    seed: int = 44,
    hide_count: int = 250,
    matched_size_per_cam: dict[str, dict[str, int]] | None = None,
    name_prefix: str = "official_open",
) -> OpenSetEpisode:
    """Build official open-set test episode (or matched-size subset if requested)."""
    rng = np.random.default_rng(seed)
    pos_gallery_by_pid: dict[int, list[MarketRecord]] = defaultdict(list)
    for rec in sorted(test_gallery_records, key=lambda r: r.filename):
        if rec.pid > 0:
            pos_gallery_by_pid[rec.pid].append(rec)

    all_pos_pids = sorted(pos_gallery_by_pid.keys())
    if hide_count >= len(all_pos_pids):
        raise ValueError(
            f"hide_count ({hide_count}) must be smaller than positive test PIDs ({len(all_pos_pids)})."
        )
    perm = rng.permutation(len(all_pos_pids)).tolist()
    hidden_set = {all_pos_pids[i] for i in perm[:hide_count]}
    hidden_pids = sorted(hidden_set)
    retained_pids = sorted(p for p in all_pos_pids if p not in hidden_set)

    # Use positive official queries (exclude -1 and 0000 in named-target experiment).
    valid_queries = [r for r in sorted(query_records, key=lambda r: r.filename) if r.pid > 0]
    probe_cams = sorted({r.camera for r in valid_queries})

    galleries_by_cam: dict[int, list[GalleryItem]] = {}
    cam_target_counts: dict[str, dict[str, int]] = {}

    for p_cam in probe_cams:
        cam_rng = np.random.default_rng(seed * 100 + p_cam)
        candidates: list[tuple[int, list[MarketRecord]]] = []
        for pid in retained_pids:
            eligible_pool = [r for r in pos_gallery_by_pid[pid] if r.camera != p_cam]
            chosen = _select_diverse_views(eligible_pool, views_per_target, cam_rng)
            if chosen:
                candidates.append((pid, chosen))

        # Matched-size gallery subset (Guide 01 §6.B.4): cap retained IDs to match calibration.
        if matched_size_per_cam is not None:
            cam_key = f"c{p_cam}"
            cap_info = matched_size_per_cam.get(cam_key)
            if cap_info is not None:
                cap = int(cap_info["unique_targets"])
                if cap < len(candidates):
                    sub_rng = np.random.default_rng(seed * 1000 + p_cam)
                    keep_idx = sorted(
                        sub_rng.permutation(len(candidates))[:cap].tolist()
                    )
                    candidates = [candidates[i] for i in keep_idx]

        g_items: list[GalleryItem] = []
        for _, recs in candidates:
            g_items.extend(
                GalleryItem(filename=r.filename, pid=r.pid, camera=r.camera) for r in recs
            )
        galleries_by_cam[p_cam] = sorted(g_items, key=lambda g: g.filename)
        cam_target_counts[f"c{p_cam}"] = {
            "unique_targets": len(candidates),
            "gallery_images": len(g_items),
        }

    enrolled_by_cam = {
        cam: {g.pid for g in items} for cam, items in galleries_by_cam.items()
    }
    probes: list[ProbeItem] = []
    excluded_known_probes: list[str] = []
    for rec in valid_queries:
        is_stranger = rec.pid in hidden_set
        if not is_stranger and rec.pid not in enrolled_by_cam.get(rec.camera, set()):
            excluded_known_probes.append(rec.filename)
            continue
        probes.append(
            ProbeItem(
                filename=rec.filename,
                pid=rec.pid,
                camera=rec.camera,
                is_stranger=is_stranger,
            )
        )

    suffix = "_matched" if matched_size_per_cam is not None else ""
    audit = {
        "positive_test_pids": len(all_pos_pids),
        "hidden_stranger_pids": len(hidden_pids),
        "retained_known_pids": len(retained_pids),
        "stranger_probes": sum(1 for p in probes if p.is_stranger),
        "known_probes": sum(1 for p in probes if not p.is_stranger),
        "excluded_known_probes_no_eligible_gallery": len(excluded_known_probes),
        "gallery_counts_by_probe_cam": cam_target_counts,
        "matched_size": matched_size_per_cam is not None,
    }
    return OpenSetEpisode(
        name=f"{name_prefix}_k{views_per_target}{suffix}",
        seed=seed,
        views_per_target=views_per_target,
        eligible_pids=all_pos_pids,
        excluded_pids=[],
        hidden_pids=hidden_pids,
        retained_pids=retained_pids,
        probes=probes,
        excluded_known_probes=excluded_known_probes,
        galleries_by_cam=galleries_by_cam,
        audit=audit,
    )


def score_episode(
    episode: OpenSetEpisode,
    embedding_by_filename: dict[str, np.ndarray],
) -> list[ScoredProbe]:
    """Compute nearest unique target & minimum exemplar distance for every probe."""
    # Pre-build per-camera gallery matrices once.
    cam_matrices: dict[int, tuple[np.ndarray, list[str], list[str]]] = {}
    for cam, items in episode.galleries_by_cam.items():
        if not items:
            cam_matrices[cam] = (np.empty((0, 512), dtype=np.float32), [], [])
            continue
        mat = np.ascontiguousarray(
            np.stack([embedding_by_filename[g.filename] for g in items], axis=0),
            dtype=np.float32,
        )
        t_ids = [f"{g.pid:04d}" for g in items]
        i_ids = [g.filename for g in items]
        cam_matrices[cam] = (mat, t_ids, i_ids)

    scored: list[ScoredProbe] = []
    for probe in episode.probes:
        mat, t_ids, i_ids = cam_matrices.get(
            probe.camera, (np.empty((0, 512), dtype=np.float32), [], [])
        )
        if mat.shape[0] == 0:
            scored.append(
                ScoredProbe(
                    filename=probe.filename,
                    true_pid=probe.pid,
                    probe_cam=probe.camera,
                    is_stranger=probe.is_stranger,
                    nearest_target_id=None,
                    nearest_distance=None,
                )
            )
            continue
        q_vec = embedding_by_filename[probe.filename]
        dists = cosine_distance_vector(q_vec, mat)
        top = rank_unique_targets(dists, t_ids, i_ids, top_k=1)
        best = top[0]
        scored.append(
            ScoredProbe(
                filename=probe.filename,
                true_pid=probe.pid,
                probe_cam=probe.camera,
                is_stranger=probe.is_stranger,
                nearest_target_id=best.target_id,
                nearest_distance=best.distance,
            )
        )
    return scored


def compute_outcomes(scored: list[ScoredProbe], tau: float) -> dict[str, Any]:
    """Evaluate all four open-set outcomes at threshold tau (accept iff d <= tau)."""
    t = float(tau)
    u_total = 0
    u_accepted = 0
    k_total = 0
    k_rejected = 0
    k_misid = 0
    k_correct = 0

    for item in scored:
        accepted = (
            item.nearest_target_id is not None
            and item.nearest_distance is not None
            and float(item.nearest_distance) <= t
        )
        if item.is_stranger:
            u_total += 1
            if accepted:
                u_accepted += 1
        else:
            k_total += 1
            if not accepted:
                k_rejected += 1
            elif item.nearest_target_id == f"{item.true_pid:04d}":
                k_correct += 1
            else:
                k_misid += 1

    u_rate = (u_accepted / u_total) if u_total else 0.0
    k_rej_rate = (k_rejected / k_total) if k_total else 0.0
    k_mis_rate = (k_misid / k_total) if k_total else 0.0
    k_cor_rate = (k_correct / k_total) if k_total else 0.0

    if k_total > 0:
        total_known = k_rej_rate + k_mis_rate + k_cor_rate
        assert abs(total_known - 1.0) < 1e-12, f"Known outcomes sum to {total_known} != 1.0"

    return {
        "threshold": t,
        "strangers_total": u_total,
        "strangers_accepted_count": u_accepted,
        "strangers_accepted_rate": u_rate,
        "known_total": k_total,
        "known_rejected_count": k_rejected,
        "known_rejected_rate": k_rej_rate,
        "known_misidentified_count": k_misid,
        "known_misidentified_rate": k_mis_rate,
        "correct_identification_count": k_correct,
        "correct_identification_rate": k_cor_rate,
        "review_queue_false_links": u_accepted + k_misid,
    }


def bootstrap_outcomes(
    scored: list[ScoredProbe],
    tau: float,
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Resample whole probe identities separately by known/unknown status for 95% CIs."""
    t = float(tau)
    stranger_by_pid: dict[int, list[int]] = defaultdict(list)  # 1 = accepted, 0 = rejected
    known_by_pid: dict[int, list[tuple[int, int, int]]] = defaultdict(list)  # (rej, mis, cor)

    for item in scored:
        accepted = (
            item.nearest_target_id is not None
            and item.nearest_distance is not None
            and float(item.nearest_distance) <= t
        )
        if item.is_stranger:
            stranger_by_pid[item.true_pid].append(1 if accepted else 0)
        else:
            if not accepted:
                known_by_pid[item.true_pid].append((1, 0, 0))
            elif item.nearest_target_id == f"{item.true_pid:04d}":
                known_by_pid[item.true_pid].append((0, 0, 1))
            else:
                known_by_pid[item.true_pid].append((0, 1, 0))

    s_pids = sorted(stranger_by_pid.keys())
    k_pids = sorted(known_by_pid.keys())
    s_counts = np.array([sum(stranger_by_pid[p]) for p in s_pids], dtype=np.float64)
    s_totals = np.array([len(stranger_by_pid[p]) for p in s_pids], dtype=np.float64)

    k_rej = np.array([sum(x[0] for x in known_by_pid[p]) for p in k_pids], dtype=np.float64)
    k_mis = np.array([sum(x[1] for x in known_by_pid[p]) for p in k_pids], dtype=np.float64)
    k_cor = np.array([sum(x[2] for x in known_by_pid[p]) for p in k_pids], dtype=np.float64)
    k_totals = np.array([len(known_by_pid[p]) for p in k_pids], dtype=np.float64)

    rng = np.random.default_rng(seed)
    sa_samples = np.empty(n_bootstrap, dtype=np.float64)
    kr_samples = np.empty(n_bootstrap, dtype=np.float64)
    km_samples = np.empty(n_bootstrap, dtype=np.float64)
    kc_samples = np.empty(n_bootstrap, dtype=np.float64)

    for b in range(n_bootstrap):
        if len(s_pids) > 0:
            si = rng.integers(0, len(s_pids), size=len(s_pids))
            sa_samples[b] = s_counts[si].sum() / max(1.0, s_totals[si].sum())
        else:
            sa_samples[b] = 0.0
        if len(k_pids) > 0:
            ki = rng.integers(0, len(k_pids), size=len(k_pids))
            kt = max(1.0, k_totals[ki].sum())
            kr_samples[b] = k_rej[ki].sum() / kt
            km_samples[b] = k_mis[ki].sum() / kt
            kc_samples[b] = k_cor[ki].sum() / kt
        else:
            kr_samples[b] = km_samples[b] = kc_samples[b] = 0.0

    def _ci(arr: np.ndarray) -> list[float]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return [float(lo), float(hi)]

    return {
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "stranger_pids": len(s_pids),
        "known_pids": len(k_pids),
        "strangers_accepted_rate_ci95": _ci(sa_samples),
        "known_rejected_rate_ci95": _ci(kr_samples),
        "known_misidentified_rate_ci95": _ci(km_samples),
        "correct_identification_rate_ci95": _ci(kc_samples),
    }
