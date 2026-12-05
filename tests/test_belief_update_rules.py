"""One test (or a few) per B3 update rule, as the plan's Step 4 gate requires."""

import math

import pytest

from carefetch.belief.update_rules import (
    decay_toward_uniform,
    fuse_scan_observation,
    is_contradicted,
    most_likely_room,
    object_is_certainly_absent,
    object_is_certainly_here,
    uniform_probabilities,
)

ROOMS = ["bedroom", "bathroom", "kitchen", "hallway", "living_room"]


def assert_adds_up_to_one(probabilities):
    assert math.isclose(sum(probabilities.values()), 1.0)


# --- Rule 1: fuse (Bayes) -------------------------------------------------------


def test_fuse_detection_matches_bayes_by_hand():
    # Uniform prior (0.2 each). Detected in the kitchen, 90% hit rate, 5% false alarms.
    posterior = fuse_scan_observation(uniform_probabilities(ROOMS), "kitchen", True, 0.9, 0.05)
    # By hand: kitchen 0.2*0.9 = 0.18; every other room 0.2*0.05 = 0.01; total 0.22.
    assert math.isclose(posterior["kitchen"], 0.18 / 0.22)
    assert math.isclose(posterior["bedroom"], 0.01 / 0.22)
    assert_adds_up_to_one(posterior)


def test_fuse_miss_lowers_the_scanned_room_but_not_to_zero():
    posterior = fuse_scan_observation(uniform_probabilities(ROOMS), "kitchen", False, 0.9, 0.05)
    # By hand: kitchen 0.2*0.1 = 0.02; others 0.2*0.95 = 0.19; total 0.78.
    assert math.isclose(posterior["kitchen"], 0.02 / 0.78)
    assert posterior["kitchen"] > 0        # a noisy miss is not proof
    assert_adds_up_to_one(posterior)


def test_two_detections_are_more_convincing_than_one():
    once = fuse_scan_observation(uniform_probabilities(ROOMS), "kitchen", True, 0.9, 0.05)
    twice = fuse_scan_observation(once, "kitchen", True, 0.9, 0.05)
    assert twice["kitchen"] > once["kitchen"]


def test_fuse_with_impossible_evidence_trusts_the_newest_evidence():
    certain_bedroom = object_is_certainly_here(uniform_probabilities(ROOMS), "bedroom")
    # A "perfect" sensor sees it in the kitchen: no room explains this, so trust the scan.
    posterior = fuse_scan_observation(certain_bedroom, "kitchen", True, 1.0, 0.0)
    assert posterior["kitchen"] == 1.0
    missed = fuse_scan_observation(object_is_certainly_here(uniform_probabilities(ROOMS), "kitchen"),
                                   "kitchen", False, 1.0, 0.0)
    assert missed["kitchen"] == 0.0 and math.isclose(missed["bedroom"], 0.25)


def test_certain_absence_and_presence():
    absent = object_is_certainly_absent(uniform_probabilities(ROOMS), "bedroom")
    assert absent["bedroom"] == 0.0 and math.isclose(absent["kitchen"], 0.25)
    present = object_is_certainly_here(uniform_probabilities(ROOMS), "bedroom")
    assert present["bedroom"] == 1.0 and sum(present.values()) == 1.0


# --- Rule 2: age (exponential decay) --------------------------------------------


def test_decay_follows_the_exponential_formula():
    certain_kitchen = object_is_certainly_here(uniform_probabilities(ROOMS), "kitchen")
    aged = decay_toward_uniform(certain_kitchen, steps_elapsed=10, decay_rate=0.05)
    weight_kept = math.exp(-0.5)
    assert math.isclose(aged["kitchen"], weight_kept + (1 - weight_kept) / 5)
    assert_adds_up_to_one(aged)


def test_older_beliefs_are_less_confident_and_zero_steps_changes_nothing():
    certain_kitchen = object_is_certainly_here(uniform_probabilities(ROOMS), "kitchen")
    after_two = decay_toward_uniform(certain_kitchen, 2, 0.05)
    after_twenty = decay_toward_uniform(certain_kitchen, 20, 0.05)
    assert 1.0 > after_two["kitchen"] > after_twenty["kitchen"] > 0.2
    assert decay_toward_uniform(certain_kitchen, 0, 0.05) == certain_kitchen


# --- Rule 3: contradiction ------------------------------------------------------


def test_contradiction_when_a_confident_belief_drops_below_threshold():
    believed = object_is_certainly_here(uniform_probabilities(ROOMS), "bedroom")
    believed = decay_toward_uniform(believed, 5, 0.05)          # still confident, about 0.82
    after_miss = fuse_scan_observation(believed, "bedroom", False, 0.9, 0.05)
    assert is_contradicted("bedroom", believed["bedroom"], after_miss, 0.5)


def test_no_contradiction_when_evidence_agrees_or_belief_was_weak():
    believed = fuse_scan_observation(uniform_probabilities(ROOMS), "bedroom", True, 0.9, 0.05)
    confirmed = fuse_scan_observation(believed, "bedroom", True, 0.9, 0.05)
    assert not is_contradicted("bedroom", believed["bedroom"], confirmed, 0.5)
    # Was never confident, so there is nothing to contradict.
    assert not is_contradicted("bedroom", 0.3, uniform_probabilities(ROOMS), 0.5)
    assert not is_contradicted(None, 0.0, uniform_probabilities(ROOMS), 0.5)


def test_most_likely_room():
    assert most_likely_room({"bedroom": 0.2, "kitchen": 0.7, "hallway": 0.1}) == ("kitchen", 0.7)
    assert most_likely_room({}) == (None, 0.0)


@pytest.mark.parametrize("detected", [True, False])
def test_rules_never_change_their_input(detected):
    original = uniform_probabilities(ROOMS)
    snapshot = dict(original)
    fuse_scan_observation(original, "kitchen", detected, 0.9, 0.05)
    decay_toward_uniform(original, 3, 0.05)
    object_is_certainly_absent(original, "kitchen")
    assert original == snapshot
