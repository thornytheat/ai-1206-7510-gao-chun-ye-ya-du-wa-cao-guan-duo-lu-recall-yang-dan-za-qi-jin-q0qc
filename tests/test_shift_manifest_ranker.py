"""Unit tests for the shift_manifest_ranker fine-ranking manifest entry."""

from __future__ import annotations

import threading
import tracemalloc
import unittest

from cryo_argon_recall.shift_manifest_ranker import (
    REASON_PER_TANK_EVAP_CAP,
    REASON_SHIFT_BUDGET_FULL,
    ManifestRuleVersion,
    ManifestTankInput,
    ShiftManifestError,
    ShiftManifestRankerService,
)


def make_tank(
    tank_id: str,
    raw_score: float,
    propensity: float,
    ctr: float = 0.6,
    slot: int = 1,
    evaporation_loss: float | None = None,
) -> ManifestTankInput:
    return ManifestTankInput(
        tank_id=tank_id,
        raw_score=raw_score,
        historical_ctr=ctr,
        exposure_propensity=propensity,
        historical_slot=slot,
        evaporation_loss=evaporation_loss,
    )


class TestShiftManifestRanker(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = ShiftManifestRankerService(
            active_config_hash="cfg-v1",
            min_propensity=0.15,
            temperature=1.0,
            per_tank_evap_cap=5.0,
            shift_evap_budget=10.0,
            exposure_threshold=0.3,
            cache_max_entries=32,
        )

    # ------------------------------------------------------------------- gates
    def test_per_tank_evaporation_cap_is_hard_even_with_compensation(self) -> None:
        # T-BAD: extremely underexposed (would get the largest IPS lift) but its
        # evaporation loss breaches the per-tank cap. Compensation must not save it.
        tanks = [
            make_tank("T-A", raw_score=1.0, propensity=0.9, evaporation_loss=2.0),
            make_tank("T-BAD", raw_score=0.2, propensity=0.01, evaporation_loss=9.0),
            make_tank("T-C", raw_score=0.8, propensity=0.8, evaporation_loss=3.0),
        ]
        manifest = self.svc.build_manifest("shift-1", tanks)
        ids = [e.tank_id for e in manifest.entries]
        self.assertNotIn("T-BAD", ids)
        self.assertIn("T-A", ids)
        self.assertIn("T-C", ids)
        bad = next(x for x in manifest.exclusions if x.tank_id == "T-BAD")
        self.assertEqual(bad.reason_code, REASON_PER_TANK_EVAP_CAP)
        # The capped tank's huge loss must never enter the budget accounting.
        self.assertLessEqual(manifest.total_evaporation_loss, 10.0)

    def test_shift_budget_is_hard_and_compensation_cannot_push_over_limit(self) -> None:
        # Per-tank cap passes for everyone, but the cumulative shift budget binds.
        tanks = [
            make_tank("T-1", raw_score=2.0, propensity=0.05, evaporation_loss=4.0),
            make_tank("T-2", raw_score=1.8, propensity=0.05, evaporation_loss=4.0),
            make_tank("T-3", raw_score=1.5, propensity=0.05, evaporation_loss=4.0),
        ]
        manifest = self.svc.build_manifest("shift-budget", tanks)
        # Budget 10 => only two of the 4.0-loss tanks fit.
        self.assertEqual(len(manifest.entries), 2)
        self.assertAlmostEqual(manifest.total_evaporation_loss, 8.0, places=9)
        self.assertAlmostEqual(manifest.budget_remaining, 2.0, places=9)
        excluded = {x.tank_id: x.reason_code for x in manifest.exclusions}
        self.assertEqual(excluded.get("T-3"), REASON_SHIFT_BUDGET_FULL)
        # No selected entry alone breaches the remaining budget.
        cumulative = 0.0
        for entry in manifest.entries:
            cumulative += entry.evaporation_loss
            self.assertLessEqual(cumulative, 10.0)

    def test_normal_evaporation_low_exposure_tank_still_enters(self) -> None:
        # T-TAIL is low-exposure but its evaporation is normal and fits the cap.
        tanks = [
            make_tank("T-HEAD", raw_score=1.2, propensity=0.95, slot=1, evaporation_loss=2.0),
            make_tank("T-TAIL", raw_score=1.1, propensity=0.18, slot=8, evaporation_loss=1.5),
        ]
        manifest = self.svc.build_manifest("shift-tail", tanks)
        ids = [e.tank_id for e in manifest.entries]
        self.assertIn("T-TAIL", ids)
        tail = next(e for e in manifest.entries if e.tank_id == "T-TAIL")
        self.assertTrue(tail.low_exposure)
        # IPS weight for the low-exposure tank must exceed the head tank's.
        head = next(e for e in manifest.entries if e.tank_id == "T-HEAD")
        self.assertGreater(tail.ips_weight, head.ips_weight)

    def test_low_exposure_compensation_promotes_tail_in_rank(self) -> None:
        # Equal raw scores, equal CTR: the low-exposure tank must be lifted to rank 1.
        tanks = [
            make_tank("T-TOP", raw_score=1.0, propensity=0.95, ctr=0.7, evaporation_loss=1.0),
            make_tank("T-TAIL", raw_score=1.0, propensity=0.18, ctr=0.7, evaporation_loss=1.0),
        ]
        manifest = self.svc.build_manifest("shift-ips", tanks)
        self.assertEqual(manifest.entries[0].tank_id, "T-TAIL")
        self.assertTrue(manifest.entries[0].promoted_by_compensation)
        self.assertFalse(manifest.entries[1].promoted_by_compensation)

    # -------------------------------------------------------------- probability
    def test_calibrated_probabilities_sum_to_one_and_are_manifest_specific(self) -> None:
        tanks = [
            make_tank("T-1", raw_score=1.5, propensity=0.9, evaporation_loss=1.0),
            make_tank("T-2", raw_score=1.2, propensity=0.5, evaporation_loss=1.0),
            make_tank("T-3", raw_score=0.9, propensity=0.3, evaporation_loss=1.0),
        ]
        manifest = self.svc.build_manifest("shift-prob", tanks)
        self.assertAlmostEqual(sum(e.calibrated_prob for e in manifest.entries), 1.0, places=9)
        all_probs = [e.calibrated_prob for e in manifest.entries]
        self.assertEqual(all_probs, sorted(all_probs, reverse=True))

        # Remove a tank: probabilities must be recalibrated over the new manifest,
        # i.e. the surviving tank's probability changes (old values are void).
        smaller = self.svc.build_manifest(
            "shift-prob",
            [t for t in tanks if t.tank_id != "T-3"],
        )
        self.assertAlmostEqual(sum(e.calibrated_prob for e in smaller.entries), 1.0, places=9)
        old_p1 = next(e for e in manifest.entries if e.tank_id == "T-1").calibrated_prob
        new_p1 = next(e for e in smaller.entries if e.tank_id == "T-1").calibrated_prob
        self.assertNotAlmostEqual(old_p1, new_p1, places=6)

    def test_empty_candidate_set_returns_safe_empty_manifest(self) -> None:
        manifest = self.svc.build_manifest("shift-empty", [])
        self.assertEqual(manifest.entries, ())
        self.assertEqual(manifest.exclusions, ())
        self.assertEqual(manifest.total_evaporation_loss, 0.0)
        self.assertEqual(manifest.budget_remaining, 10.0)

    # ------------------------------------------------------------- rule version
    def test_rule_change_voids_cached_ranks_and_probabilities(self) -> None:
        tanks = [
            make_tank("T-1", raw_score=1.0, propensity=0.9, evaporation_loss=1.0),
            make_tank("T-2", raw_score=1.0, propensity=0.2, evaporation_loss=1.0),
        ]
        m1 = self.svc.build_manifest("shift-rule", tanks)
        m1_cached = self.svc.build_manifest("shift-rule", tanks)
        self.assertTrue(m1_cached.cache_hit)
        self.assertEqual(m1.rule_version.rule_version, m1_cached.rule_version.rule_version)
        self.assertEqual(m1_cached.manifest_generation, m1.manifest_generation)

        # Rotate the minimum propensity floor -> new rule version, cache voided.
        new_rule = self.svc.set_rule(
            config_hash="cfg-v2",
            min_propensity=0.30,
            temperature=1.0,
            per_tank_evap_cap=5.0,
            shift_evap_budget=10.0,
            exposure_threshold=0.3,
        )
        self.assertNotEqual(new_rule.rule_version, m1.rule_version.rule_version)
        self.assertEqual(self.svc.cache_size(), 0)

        m2 = self.svc.build_manifest("shift-rule", tanks)
        self.assertFalse(m2.cache_hit)
        self.assertEqual(m2.rule_version.rule_version, new_rule.rule_version)
        self.assertGreater(m2.manifest_generation, m1.manifest_generation)
        # With a higher propensity floor the IPS lift shrinks; probabilities move.
        p_old = {e.tank_id: e.calibrated_prob for e in m1.entries}
        p_new = {e.tank_id: e.calibrated_prob for e in m2.entries}
        self.assertNotAlmostEqual(p_old["T-2"], p_new["T-2"], places=6)

    def test_input_score_or_slot_change_changes_fingerprint_and_output(self) -> None:
        tanks = [
            make_tank("T-1", raw_score=1.0, propensity=0.9, slot=2, evaporation_loss=1.0),
            make_tank("T-2", raw_score=0.8, propensity=0.9, slot=4, evaporation_loss=1.0),
        ]
        m1 = self.svc.build_manifest("shift-in", tanks)
        # Same call hits the cache.
        self.assertTrue(self.svc.build_manifest("shift-in", tanks).cache_hit)

        # Raw score changes: old ranking must not be reused.
        tanks2 = [
            make_tank("T-1", raw_score=0.4, propensity=0.9, slot=2, evaporation_loss=1.0),
            make_tank("T-2", raw_score=0.8, propensity=0.9, slot=4, evaporation_loss=1.0),
        ]
        m2 = self.svc.build_manifest("shift-in", tanks2)
        self.assertFalse(m2.cache_hit)
        self.assertNotEqual(m1.input_fingerprint, m2.input_fingerprint)
        self.assertEqual(m2.entries[0].tank_id, "T-2")

        # Historical slot change also invalidates.
        tanks3 = [
            make_tank("T-1", raw_score=1.0, propensity=0.9, slot=9, evaporation_loss=1.0),
            make_tank("T-2", raw_score=0.8, propensity=0.9, slot=4, evaporation_loss=1.0),
        ]
        m3 = self.svc.build_manifest("shift-in", tanks3)
        self.assertNotEqual(m3.input_fingerprint, m1.input_fingerprint)

    def test_pinned_rule_version_keeps_one_order_on_a_single_rule_set(self) -> None:
        # A caller may pin an explicit rule object; switching the active rule must
        # not affect orders still pinned to the old rule (切版期间整单只用一版规则).
        pinned = ManifestRuleVersion(
            rule_version="rule-pinned",
            config_hash="cfg-pin",
            min_propensity=0.15,
            temperature=1.0,
            per_tank_evap_cap=5.0,
            shift_evap_budget=10.0,
            exposure_threshold=0.3,
        )
        tanks = [make_tank("T-1", raw_score=1.0, propensity=0.2, evaporation_loss=1.0)]
        m_pin = self.svc.build_manifest("shift-pin", tanks, rule=pinned)
        self.svc.set_rule(
            config_hash="cfg-v9",
            min_propensity=0.45,
            per_tank_evap_cap=5.0,
            shift_evap_budget=10.0,
        )
        m_pin_again = self.svc.build_manifest("shift-pin", tanks, rule=pinned)
        self.assertEqual(m_pin.rule_version.rule_version, "rule-pinned")
        self.assertEqual(m_pin_again.rule_version.rule_version, "rule-pinned")
        self.assertEqual(
            [e.to_dict() for e in m_pin.entries],
            [e.to_dict() for e in m_pin_again.entries],
        )

    # ------------------------------------------------------------ concurrency
    def test_concurrent_identical_requests_return_identical_manifest(self) -> None:
        tanks = [
            make_tank(f"T-{i}", raw_score=2.0 - i * 0.1, propensity=0.2 + i * 0.05,
                      evaporation_loss=0.5 + i * 0.1)
            for i in range(6)
        ]
        results: list[dict] = []
        errors: list[Exception] = []
        barrier = threading.Barrier(8)

        def worker() -> None:
            try:
                barrier.wait()
                manifest = self.svc.build_manifest("shift-concurrent", tanks)
                results.append(manifest.to_dict())
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 8)
        # cache_hit depends purely on thread scheduling; the manifest payload must
        # be byte-identical across the whole concurrent burst regardless of it.
        payloads = [{k: v for k, v in payload.items() if k != "cache_hit"} for payload in results]
        first = payloads[0]
        for other in payloads[1:]:
            self.assertEqual(other, first)
        follow_up = self.svc.build_manifest("shift-concurrent", tanks)
        self.assertTrue(follow_up.cache_hit)
        follow_payload = {k: v for k, v in follow_up.to_dict().items() if k != "cache_hit"}
        self.assertEqual(follow_payload, first)

    # ------------------------------------------------------------- memory bound
    def test_bounded_lru_cache_memory_does_not_grow_with_request_count(self) -> None:
        svc = ShiftManifestRankerService(
            per_tank_evap_cap=5.0,
            shift_evap_budget=100.0,
            cache_max_entries=16,
        )
        tracemalloc.start()
        try:
            for batch in range(400):
                tanks = [
                    make_tank(f"T-{batch}-{i}", raw_score=1.0 + i * 0.01, propensity=0.5,
                              evaporation_loss=0.1)
                    for i in range(10)
                ]
                svc.build_manifest(f"shift-{batch}", tanks)
                self.assertLessEqual(svc.cache_size(), 16)
            _, peak_kb = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        # Cache size hard cap is the primary structural guarantee.
        self.assertEqual(svc.cache_size(), 16)
        # 400 distinct batches x 10 tanks each, yet peak heap stays in a tight band
        # (well below what retaining every manifest would cost).
        self.assertLess(peak_kb / 1024.0, 2_000.0)

    def test_lru_eviction_recomputes_oldest_fingerprint(self) -> None:
        svc = ShiftManifestRankerService(
            per_tank_evap_cap=5.0, shift_evap_budget=10.0, cache_max_entries=2
        )
        tanks_a = [make_tank("A-1", raw_score=1.0, propensity=0.5, evaporation_loss=1.0)]
        tanks_b = [make_tank("B-1", raw_score=1.0, propensity=0.5, evaporation_loss=1.0)]
        tanks_c = [make_tank("C-1", raw_score=1.0, propensity=0.5, evaporation_loss=1.0)]
        svc.build_manifest("sA", tanks_a)
        svc.build_manifest("sB", tanks_b)
        svc.build_manifest("sC", tanks_c)  # evicts sA
        self.assertEqual(svc.cache_size(), 2)
        recomputed = svc.build_manifest("sA", tanks_a)
        self.assertFalse(recomputed.cache_hit)
        self.assertEqual(svc.cache_size(), 2)

    # ------------------------------------------------------------- validation
    def test_duplicate_tank_ids_rejected(self) -> None:
        tanks = [
            make_tank("DUP", raw_score=1.0, propensity=0.5, evaporation_loss=1.0),
            make_tank("DUP", raw_score=0.9, propensity=0.5, evaporation_loss=1.0),
        ]
        with self.assertRaises(ShiftManifestError) as ctx:
            self.svc.build_manifest("shift-dup", tanks)
        self.assertEqual(ctx.exception.code, "DUPLICATE_TANK_ID")

    def test_evaporation_derived_from_volume_and_boiloff(self) -> None:
        item = ManifestTankInput(
            tank_id="T-DERIVED",
            raw_score=1.0,
            historical_ctr=0.6,
            exposure_propensity=0.2,
            historical_slot=3,
            evaporation_loss=None,
            volume_m3=10.0,
            boiloff_rate_pct_day=0.5,  # 0.5%/day * 10 m3 = 0.05 m3/day; * 2 days = 0.1 m3
        )
        manifest = self.svc.build_manifest("shift-derive", [item], shift_days=2.0)
        self.assertAlmostEqual(manifest.entries[0].evaporation_loss, 0.1, places=9)

    def test_invalid_rule_arguments_rejected(self) -> None:
        with self.assertRaises(ShiftManifestError):
            ShiftManifestRankerService(min_propensity=0.0)
        with self.assertRaises(ShiftManifestError):
            ShiftManifestRankerService(temperature=0.0)
        with self.assertRaises(ShiftManifestError):
            ShiftManifestRankerService(per_tank_evap_cap=-1.0)
        with self.assertRaises(ShiftManifestError):
            ShiftManifestRankerService(cache_max_entries=0)


if __name__ == "__main__":
    unittest.main()
