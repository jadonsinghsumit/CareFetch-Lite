"""The update rules of the uncertainty-aware belief state (B3), as small pure functions.

For every object, B3 keeps a probability for each room: "how likely is it
that the object is in this room?". The numbers always add up to 1.

The four rules from the plan:

    1. Fuse       - Bayes update from a scan: seeing (or not seeing) an object
                    in a room changes the probabilities, using the known hit
                    and false-alarm rates of the sensor.
    2. Age        - Exponential decay: with every step that passes, each
                    distribution drifts back toward "could be anywhere",
                    because objects can be moved by other people.
    3. Contradict - If the room we were fairly sure about drops below the
                    confidence threshold after new evidence, the belief is
                    marked as contradicted.
    4. Predict and verify - Before an action we write down what we expect;
                    afterwards we check it. (The checking lives in the belief
                    manager, because it needs the action and its result.)

Each function returns a new dictionary and never changes its input.
"""

import math

RoomProbabilities = dict[str, float]


def uniform_probabilities(room_names: list[str]) -> RoomProbabilities:
    """Equal chance for every room: we know nothing yet."""
    share = 1.0 / len(room_names)
    return {room_name: share for room_name in room_names}


def normalise(probabilities: RoomProbabilities) -> RoomProbabilities:
    """Scale the numbers so they add up to 1. Returns {} if they add up to 0."""
    total = sum(probabilities.values())
    if total <= 0:
        return {}
    return {room_name: value / total for room_name, value in probabilities.items()}


# ---------------------------------------------------------------------------
# Rule 1: fuse a scan with Bayes' rule
# ---------------------------------------------------------------------------


def fuse_scan_observation(
    probabilities: RoomProbabilities,
    scanned_room: str,
    detected: bool,
    detection_probability: float,
    false_positive_probability: float,
) -> RoomProbabilities:
    """Bayes update after scanning one room for one object.

    How likely is this scan result if the object is in room R?
        R is the scanned room:   detected -> detection_probability,
                                 missed   -> 1 - detection_probability
        R is any other room:     detected -> false_positive_probability,
                                 missed   -> 1 - false_positive_probability
    New probability of R = old probability x that likelihood, then normalised.
    """
    updated = {}
    for room_name, prior in probabilities.items():
        object_is_in_scanned_room = room_name == scanned_room
        if detected:
            likelihood = detection_probability if object_is_in_scanned_room else false_positive_probability
        else:
            likelihood = (1 - detection_probability) if object_is_in_scanned_room else (1 - false_positive_probability)
        updated[room_name] = prior * likelihood

    posterior = normalise(updated)
    if posterior:
        return posterior
    # Every room got probability 0: the evidence contradicts everything we
    # believed (for example a "perfect" sensor that was fooled). Trust the
    # newest evidence instead of dividing by zero.
    if detected:
        return {room_name: (1.0 if room_name == scanned_room else 0.0) for room_name in probabilities}
    other_rooms = [room_name for room_name in probabilities if room_name != scanned_room]
    spread = uniform_probabilities(other_rooms) if other_rooms else {}
    return {room_name: spread.get(room_name, 0.0) for room_name in probabilities}


def object_is_certainly_absent(probabilities: RoomProbabilities, room_name: str) -> RoomProbabilities:
    """A failed pick ("not in this room") is certain: set that room to 0."""
    updated = dict(probabilities)
    updated[room_name] = 0.0
    posterior = normalise(updated)
    if posterior:
        return posterior
    other_rooms = [name for name in probabilities if name != room_name]
    spread = uniform_probabilities(other_rooms) if other_rooms else {}
    return {name: spread.get(name, 0.0) for name in probabilities}


def object_is_certainly_here(probabilities: RoomProbabilities, room_name: str) -> RoomProbabilities:
    """A failed grasp proves the object is in this room: all probability goes here."""
    return {name: (1.0 if name == room_name else 0.0) for name in probabilities}


# ---------------------------------------------------------------------------
# Rule 2: age, as exponential decay toward "could be anywhere"
# ---------------------------------------------------------------------------


def decay_toward_uniform(probabilities: RoomProbabilities, steps_elapsed: int, decay_rate: float) -> RoomProbabilities:
    """Blend the belief with a uniform one; older beliefs are blended more.

    weight_kept = exp(-decay_rate x steps_elapsed), so after k steps a belief of
    1.0 has fallen to weight_kept + (1 - weight_kept) / number_of_rooms.
    """
    if steps_elapsed <= 0 or not probabilities:
        return dict(probabilities)
    weight_kept = math.exp(-decay_rate * steps_elapsed)
    uniform_share = 1.0 / len(probabilities)
    return {
        room_name: weight_kept * value + (1 - weight_kept) * uniform_share
        for room_name, value in probabilities.items()
    }


# ---------------------------------------------------------------------------
# Rule 3: contradiction check
# ---------------------------------------------------------------------------


def most_likely_room(probabilities: RoomProbabilities) -> tuple[str | None, float]:
    """The room with the highest probability, and that probability. Ties go to the first room."""
    if not probabilities:
        return None, 0.0
    best_room = max(probabilities, key=lambda room_name: probabilities[room_name])
    return best_room, probabilities[best_room]


def is_contradicted(
    believed_room_before: str | None,
    confidence_before: float,
    probabilities_after: RoomProbabilities,
    confidence_threshold: float,
) -> bool:
    """True if we were fairly sure about a room, and new evidence knocked it below the threshold."""
    if believed_room_before is None or confidence_before < confidence_threshold:
        return False
    return probabilities_after.get(believed_room_before, 0.0) < confidence_threshold
