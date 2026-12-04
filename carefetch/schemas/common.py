"""Small building blocks shared by every schema file.

Every room, object and door is called by a short lowercase name such as
"kitchen" or "water_bottle". Keeping one naming rule everywhere means the
agent, the world and the belief manager always spell names the same way.
"""

from typing import Annotated

from pydantic import Field

# A name must start with a lowercase letter and then use only lowercase
# letters, digits and underscores. Examples: "kitchen", "living_room".
NAME_PATTERN = r"^[a-z][a-z0-9_]*$"

# Use this type for any room, object or door name.
EntityName = Annotated[
    str,
    Field(
        pattern=NAME_PATTERN,
        min_length=1,
        max_length=40,
        description="Lowercase name using letters, digits and underscores, e.g. 'living_room'.",
    ),
]

# A probability is a number between 0 and 1, inclusive.
Probability = Annotated[float, Field(ge=0.0, le=1.0)]

# A step number counts the tool calls in one episode, starting at 0.
StepNumber = Annotated[int, Field(ge=0)]

# The special place name that means "hand the object to the person".
HUMAN_PLACE_NAME = "human"

# The special place name that means "the robot is holding it".
ROBOT_PLACE_NAME = "robot"

# Rooms and objects may not use these names, so they never get mixed up.
RESERVED_NAMES = {HUMAN_PLACE_NAME, ROBOT_PLACE_NAME}
