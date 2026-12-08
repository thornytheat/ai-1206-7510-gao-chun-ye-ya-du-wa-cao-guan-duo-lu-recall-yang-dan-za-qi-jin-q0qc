"""Data contracts for the shift-level shippable tank manifest fine-ranking entry.

A *manifest* is the single ranked list handed to the furnace area for one shift.
Every probability printed on a manifest is calibrated exclusively against the
tanks surviving on that manifest version; once the rule version (minimum
propensity floor, raw score inputs, or historical slots) changes, prior ranks
and probabilities are void.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ManifestRuleVersion:
    """Immutable rule bundle. Any field change rotates ``rule_version`` and voids prior manifests."""

    rule_version: str
    config_hash: str
    min_propensity: float
    temperature: float
    per_tank_evap_cap: float
    shift_evap_budget: float
    exposure_threshold: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "config_hash": self.config_hash,
            "min_propensity": self.min_propensity,
            "temperature": self.temperature,
            "per_tank_evap_cap": self.per_tank_evap_cap,
            "shift_evap_budget": self.shift_evap_budget,
            "exposure_threshold": self.exposure_threshold,
        }


@dataclass(frozen=True)
class ManifestTankInput:
    """One tank candidate entering the fine-ranking manifest entry.

    ``evaporation_loss`` is the shift-horizon evaporation loss in standard
    volume units. When absent it is derived deterministically from
    ``volume_m3 * boiloff_rate_pct_day / 100 * shift_days``.
    """

    tank_id: str
    raw_score: float
    historical_ctr: float
    exposure_propensity: float
    historical_slot: int
    evaporation_loss: float | None = None
    volume_m3: float = 0.0
    boiloff_rate_pct_day: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "tank_id": self.tank_id,
            "raw_score": self.raw_score,
            "historical_ctr": self.historical_ctr,
            "exposure_propensity": self.exposure_propensity,
            "historical_slot": self.historical_slot,
            "evaporation_loss": self.evaporation_loss,
            "volume_m3": self.volume_m3,
            "boiloff_rate_pct_day": self.boiloff_rate_pct_day,
        }


@dataclass(frozen=True)
class ManifestExclusion:
    """A tank dropped before ranking, with the reason code (compensation never overrides this)."""

    tank_id: str
    reason_code: str
    evaporation_loss: float
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "tank_id": self.tank_id,
            "reason_code": self.reason_code,
            "evaporation_loss": round(self.evaporation_loss, 8),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ManifestEntry:
    """One ranked line of the shift manifest; probabilities sum to 1 over the manifest."""

    tank_id: str
    rank: int
    raw_score: float
    exposure_propensity: float
    ips_weight: float
    compensated_score: float
    evaporation_loss: float
    low_exposure: bool
    promoted_by_compensation: bool
    calibrated_prob: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "tank_id": self.tank_id,
            "rank": self.rank,
            "raw_score": round(self.raw_score, 8),
            "exposure_propensity": round(self.exposure_propensity, 8),
            "ips_weight": round(self.ips_weight, 8),
            "compensated_score": round(self.compensated_score, 8),
            "evaporation_loss": round(self.evaporation_loss, 8),
            "low_exposure": self.low_exposure,
            "promoted_by_compensation": self.promoted_by_compensation,
            "calibrated_prob": round(self.calibrated_prob, 8),
        }


@dataclass(frozen=True)
class ShiftManifest:
    """The full, version-bound output of the fine-ranking manifest entry."""

    shift_id: str
    rule_version: ManifestRuleVersion
    manifest_generation: int
    entries: tuple[ManifestEntry, ...] = field(default_factory=tuple)
    exclusions: tuple[ManifestExclusion, ...] = field(default_factory=tuple)
    total_evaporation_loss: float = 0.0
    shift_evap_budget: float = 0.0
    budget_remaining: float = 0.0
    input_fingerprint: str = ""
    cache_hit: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "shift_id": self.shift_id,
            "rule_version": self.rule_version.to_dict(),
            "manifest_generation": self.manifest_generation,
            "total_evaporation_loss": round(self.total_evaporation_loss, 8),
            "shift_evap_budget": round(self.shift_evap_budget, 8),
            "budget_remaining": round(self.budget_remaining, 8),
            "input_fingerprint": self.input_fingerprint,
            "cache_hit": self.cache_hit,
            "entries": [item.to_dict() for item in self.entries],
            "exclusions": [item.to_dict() for item in self.exclusions],
            "probability_mass": round(sum(e.calibrated_prob for e in self.entries), 10),
            "tank_count": len(self.entries),
        }
