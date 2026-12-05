"""Make variations of a world config, for checks and experiments.

with_shuffled_objects() puts every object in a random room chosen from a seed.
It is useful when testing an agent: whoever plays the model cannot rely on
knowing the example apartment's layout.
"""

import random

from carefetch.schemas.world import WorldConfig


def with_shuffled_objects(config: WorldConfig, shuffle_seed: int, avoid_human_room: bool = True) -> WorldConfig:
    """Return a copy of the config with each object moved to a seeded random room.

    With avoid_human_room=True, no object starts in the person's room, so every
    fetch really needs a trip.
    """
    shuffled_config = WorldConfig.model_validate_json(config.model_dump_json())
    room_chooser = random.Random(shuffle_seed)
    candidate_rooms = [
        room.name for room in shuffled_config.rooms
        if not (avoid_human_room and room.name == shuffled_config.human_room)
    ]
    for world_object in shuffled_config.objects:
        world_object.start_room = room_chooser.choice(candidate_rooms)
    # Validate again so the result is guaranteed to be a correct config.
    return WorldConfig.model_validate_json(shuffled_config.model_dump_json())
