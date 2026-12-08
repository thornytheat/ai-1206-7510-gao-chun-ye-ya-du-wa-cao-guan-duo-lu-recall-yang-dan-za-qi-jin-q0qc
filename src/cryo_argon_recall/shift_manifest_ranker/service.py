"""Shift-level shippable tank manifest fine-ranking service.

Guarantees implemented here:

1. Low-exposure tanks are rescued by inverse-propensity (IPS/SNIPS) compensation,
   but evaporation gates are *hard*: no amount of compensation can promote a tank
   whose evaporation loss exceeds the per-tank cap or the remaining shift budget.
2. A normally-evaporating low-exposure tank still enters the manifest.
3. Calibrated probabilities are softmax-normalized over the surviving manifest
   only, so they correspond to exactly this manifest version.
4. A rule change (min propensity, raw scores, historical slots, caps, temperature)
   rotates ``rule_version`` / ``manifest_generation`` and voids every cached rank
   and probability. A single order always uses one rule version end to end.
5. Concurrent identical requests collapse onto one computation (singleflight) and
   return byte-identical manifests; the response cache is a bounded LRU, so peak
   memory stays flat under continuous replays of distinct batches.
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from dataclasses import replace
from typing import Sequence

from ..vapor_ips_ranker import stable_softmax
from .contracts import (
    ManifestEntry,
    ManifestExclusion,
    ManifestRuleVersion,
    ManifestTankInput,
    ShiftManifest,
)

# Reason codes are part of the audit contract and must stay stable strings.
REASON_PER_TANK_EVAP_CAP = "EVAPORATION_PER_TANK_CAP_EXCEEDED"
REASON_SHIFT_BUDGET_FULL = "EVAPORATION_SHIFT_BUDGET_EXHAUSTED"


class ShiftManifestError(ValueError):
    """Raised on invalid manifest request arguments."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"{code}: {message}")


class ShiftManifestRankerService:
    """Builds version-bound, evaporation-budgeted, IPS-compensated shift manifests."""

    def __init__(
        self,
        active_config_hash: str = "init",
        min_propensity: float = 0.15,
        temperature: float = 1.0,
        per_tank_evap_cap: float = float("inf"),
        shift_evap_budget: float = float("inf"),
        exposure_threshold: float = 0.3,
        cache_max_entries: int = 256,
    ) -> None:
        if cache_max_entries < 1:
            raise ShiftManifestError("INVALID_CACHE_SIZE", "cache_max_entries must be >= 1")
        self._lock = threading.RLock()
        # Bounded LRU: memory used by cached manifests is O(cache_max_entries),
        # never O(number of requests served).
        self._cache: OrderedDict[str, ShiftManifest] = OrderedDict()
        self.cache_max_entries = cache_max_entries
        # Per-key singleflight locks so concurrent identical inputs compute once.
        self._inflight: dict[str, threading.Event] = {}
        self.invalidation_count = 0
        self.manifest_generation = 0
        self.active_rule = self._build_rule(
            config_hash=active_config_hash,
            min_propensity=min_propensity,
            temperature=temperature,
            per_tank_evap_cap=per_tank_evap_cap,
            shift_evap_budget=shift_evap_budget,
            exposure_threshold=exposure_threshold,
        )

    # ------------------------------------------------------------------ rules
    @staticmethod
    def _build_rule(
        config_hash: str,
        min_propensity: float,
        temperature: float,
        per_tank_evap_cap: float,
        shift_evap_budget: float,
        exposure_threshold: float,
    ) -> ManifestRuleVersion:
        if not (0.0 < min_propensity <= 1.0):
            raise ShiftManifestError("INVALID_PROPENSITY_FLOOR", "min_propensity must be in (0, 1]")
        if temperature <= 0.0:
            raise ShiftManifestError("INVALID_TEMPERATURE", "temperature must be strictly positive")
        if per_tank_evap_cap < 0.0:
            raise ShiftManifestError("INVALID_EVAP_CAP", "per_tank_evap_cap must be >= 0")
        if shift_evap_budget < 0.0:
            raise ShiftManifestError("INVALID_EVAP_BUDGET", "shift_evap_budget must be >= 0")
        if not (0.0 < exposure_threshold <= 1.0):
            raise ShiftManifestError("INVALID_EXPOSURE_THRESHOLD", "exposure_threshold must be in (0, 1]")
        digest_src = "|".join(
            [
                config_hash,
                f"pmin={min_propensity:.12g}",
                f"T={temperature:.12g}",
                f"cap={per_tank_evap_cap:.12g}",
                f"budget={shift_evap_budget:.12g}",
                f"expo={exposure_threshold:.12g}",
            ]
        )
        rule_version = "rule-" + hashlib.sha256(digest_src.encode("utf-8")).hexdigest()[:16]
        return ManifestRuleVersion(
            rule_version=rule_version,
            config_hash=config_hash,
            min_propensity=min_propensity,
            temperature=temperature,
            per_tank_evap_cap=per_tank_evap_cap,
            shift_evap_budget=shift_evap_budget,
            exposure_threshold=exposure_threshold,
        )

    def set_rule(
        self,
        config_hash: str,
        min_propensity: float,
        temperature: float = 1.0,
        per_tank_evap_cap: float = float("inf"),
        shift_evap_budget: float = float("inf"),
        exposure_threshold: float = 0.3,
    ) -> ManifestRuleVersion:
        """Rotate the active rule version; voids all cached manifests and probabilities."""
        new_rule = self._build_rule(
            config_hash=config_hash,
            min_propensity=min_propensity,
            temperature=temperature,
            per_tank_evap_cap=per_tank_evap_cap,
            shift_evap_budget=shift_evap_budget,
            exposure_threshold=exposure_threshold,
        )
        with self._lock:
            if new_rule.rule_version != self.active_rule.rule_version:
                self.invalidate_cache(new_rule.config_hash)
                self.active_rule = new_rule
            return self.active_rule

    def invalidate_cache(self, new_config_hash: str) -> int:
        """Cache-invalidation subscriber hook invoked on policy config_hash rotation."""
        with self._lock:
            cleared = len(self._cache)
            self._cache.clear()
            self._inflight.clear()
            self.invalidation_count += 1
            self.manifest_generation += 1
            return cleared

    def cache_size(self) -> int:
        with self._lock:
            return len(self._cache)

    # -------------------------------------------------------------- fingerprint
    @staticmethod
    def _fingerprint(shift_id: str, rule: ManifestRuleVersion, items: Sequence[ManifestTankInput], shift_days: float) -> str:
        """Deterministic content hash covering rule version AND every score/slot input.

        A change in raw scores or historical slots therefore changes the key, so
        stale rankings can never be served under new inputs.
        """
        parts = [shift_id, rule.rule_version, f"days={shift_days:.12g}"]
        for item in sorted(items, key=lambda c: c.tank_id):
            evap_repr = "None" if item.evaporation_loss is None else f"{round(float(item.evaporation_loss), 12):.12g}"
            parts.append(
                "|".join(
                    [
                        item.tank_id,
                        f"raw={round(float(item.raw_score), 12):.12g}",
                        f"ctr={round(float(item.historical_ctr), 12):.12g}",
                        f"prop={round(float(item.exposure_propensity), 12):.12g}",
                        f"slot={int(item.historical_slot)}",
                        f"evap={evap_repr}",
                        f"vol={round(float(item.volume_m3), 12):.12g}",
                        f"boil={round(float(item.boiloff_rate_pct_day), 12):.12g}",
                    ]
                )
            )
        return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()

    @staticmethod
    def _resolve_evaporation(item: ManifestTankInput, shift_days: float) -> float:
        if item.evaporation_loss is not None:
            loss = float(item.evaporation_loss)
        else:
            loss = float(item.volume_m3) * (float(item.boiloff_rate_pct_day) / 100.0) * float(shift_days)
        if loss < 0.0 or not (loss == loss):
            raise ShiftManifestError("INVALID_EVAPORATION", f"tank {item.tank_id} has negative/NaN evaporation loss")
        return loss

    def _ips_weight(self, propensity: float, floor: float) -> float:
        bounded = max(float(propensity), max(floor, 1e-9))
        return 1.0 / min(1.0, bounded)

    # ------------------------------------------------------------------- build
    def build_manifest(
        self,
        shift_id: str,
        candidates: Sequence[ManifestTankInput],
        rule: ManifestRuleVersion | None = None,
        shift_days: float = 1.0,
    ) -> ShiftManifest:
        """Return the deterministic, version-bound shippable manifest for one shift.

        Thread safety: concurrent calls with the same shift and inputs share one
        computation and receive identical outputs.
        """
        if not isinstance(shift_id, str) or not shift_id.strip():
            raise ShiftManifestError("MISSING_SHIFT_ID", "shift_id is required")
        if shift_days <= 0.0:
            raise ShiftManifestError("INVALID_SHIFT_DAYS", "shift_days must be strictly positive")
        items = list(candidates)
        if len({c.tank_id for c in items}) != len(items):
            raise ShiftManifestError("DUPLICATE_TANK_ID", "candidate tank_id values must be unique")

        with self._lock:
            eff_rule = rule or self.active_rule
            fingerprint = self._fingerprint(shift_id, eff_rule, items, shift_days)

            cached = self._cache.get(fingerprint)
            if cached is not None:
                self._cache.move_to_end(fingerprint)
                return replace(cached, cache_hit=True)

            waiter = self._inflight.get(fingerprint)
            if waiter is not None:
                event = waiter
                should_wait = True
            else:
                event = threading.Event()
                self._inflight[fingerprint] = event
                should_wait = False

        if should_wait:
            event.wait()
            with self._lock:
                cached = self._cache.get(fingerprint)
                if cached is not None:
                    self._cache.move_to_end(fingerprint)
                    # Followers observe the same payload as the leader: only the
                    # first ever computation carries cache_hit=False.
                    return replace(cached, cache_hit=False)
                # Defensive fallback: leader was interrupted before storing; recompute below.

        try:
            manifest = self._compute_manifest(shift_id, items, eff_rule, shift_days, fingerprint)
            with self._lock:
                # Store before releasing waiters so every follower observes the cached manifest.
                existing = self._cache.get(fingerprint)
                if existing is None:
                    self._cache[fingerprint] = manifest
                    self._cache.move_to_end(fingerprint)
                    while len(self._cache) > self.cache_max_entries:
                        self._cache.popitem(last=False)
                else:
                    manifest = existing
        finally:
            with self._lock:
                event.set()
                self._inflight.pop(fingerprint, None)

        return manifest

    def _compute_manifest(
        self,
        shift_id: str,
        items: list[ManifestTankInput],
        rule: ManifestRuleVersion,
        shift_days: float,
        fingerprint: str,
    ) -> ShiftManifest:
        # ---- Stage 1: hard per-tank evaporation gate (compensation cannot override)
        eligible: list[ManifestTankInput] = []
        exclusions: list[ManifestExclusion] = []
        evap_by_id: dict[str, float] = {}
        for item in items:
            loss = self._resolve_evaporation(item, shift_days)
            evap_by_id[item.tank_id] = loss
            if loss > rule.per_tank_evap_cap:
                exclusions.append(
                    ManifestExclusion(
                        tank_id=item.tank_id,
                        reason_code=REASON_PER_TANK_EVAP_CAP,
                        evaporation_loss=loss,
                        detail=(
                            f"evaporation {loss:.6g} exceeds per-tank cap {rule.per_tank_evap_cap:.6g}; "
                            "IPS compensation is not allowed to override this gate"
                        ),
                    )
                )
                continue
            eligible.append(item)

        # ---- Stage 2: IPS/SNIPS propensity compensation on eligible tanks only
        raw_ips = [self._ips_weight(c.exposure_propensity, rule.min_propensity) for c in eligible]
        ips_sum = max(sum(raw_ips), 1e-12)
        snips = [w / ips_sum * len(eligible) for w in raw_ips]

        compensated: list[tuple[ManifestTankInput, float, float, float, bool]] = []
        for cand, w_raw, w_snips in zip(eligible, raw_ips, snips):
            low_exposure = float(cand.exposure_propensity) <= rule.exposure_threshold
            # Debiased logit: raw score plus a propensity-compensated fulfillment
            # lift. SNIPS keeps the lift variance bounded for very low propensities.
            compensated_score = float(cand.raw_score) + float(cand.historical_ctr) * (w_snips - 1.0)
            compensated.append((cand, w_raw, w_snips, compensated_score, low_exposure))

        compensated.sort(key=lambda row: (-round(row[3], 12), row[0].tank_id))

        # ---- Stage 3: hard shift evaporation budget, greedy in compensated order
        remaining = rule.shift_evap_budget
        selected: list[tuple[ManifestTankInput, float, float, float, bool]] = []
        for row in compensated:
            cand = row[0]
            loss = evap_by_id[cand.tank_id]
            if loss > remaining:
                exclusions.append(
                    ManifestExclusion(
                        tank_id=cand.tank_id,
                        reason_code=REASON_SHIFT_BUDGET_FULL,
                        evaporation_loss=loss,
                        detail=(
                            f"evaporation {loss:.6g} exceeds remaining shift budget {remaining:.6g}; "
                            "compensation cannot promote a tank past the budget"
                        ),
                    )
                )
                continue
            selected.append(row)
            remaining -= loss

        # ---- Stage 4: probabilities calibrated over THIS manifest only
        logits = [row[3] for row in selected]
        probs = stable_softmax(logits, temperature=rule.temperature) if selected else []

        entries: list[ManifestEntry] = []
        for rank, (row, prob) in enumerate(zip(selected, probs), start=1):
            cand, w_raw, _w_snips, comp_score, low_exposure = row
            # Promoted iff compensation gives this low-exposure tank a real edge
            # over a peer with an equal-or-better raw score that it now outranks.
            # Pure tank_id tie-breaks with no score delta do not count.
            promoted = bool(
                low_exposure
                and any(
                    other[0].tank_id != cand.tank_id
                    and float(other[0].raw_score) >= float(cand.raw_score)
                    and comp_score - other[3] > 1e-12
                    for other in selected
                )
            )
            entries.append(
                ManifestEntry(
                    tank_id=cand.tank_id,
                    rank=rank,
                    raw_score=float(cand.raw_score),
                    exposure_propensity=float(cand.exposure_propensity),
                    ips_weight=w_raw,
                    compensated_score=comp_score,
                    evaporation_loss=evap_by_id[cand.tank_id],
                    low_exposure=low_exposure,
                    promoted_by_compensation=promoted,
                    calibrated_prob=prob,
                )
            )

        total_loss = sum(entry.evaporation_loss for entry in entries)
        # Exclusion order is made deterministic regardless of the greedy path.
        exclusions.sort(key=lambda x: (x.reason_code, x.tank_id))

        with self._lock:
            generation = self.manifest_generation

        return ShiftManifest(
            shift_id=shift_id,
            rule_version=rule,
            manifest_generation=generation,
            entries=tuple(entries),
            exclusions=tuple(exclusions),
            total_evaporation_loss=total_loss,
            shift_evap_budget=rule.shift_evap_budget,
            budget_remaining=remaining,
            input_fingerprint=fingerprint,
            cache_hit=False,
        )
