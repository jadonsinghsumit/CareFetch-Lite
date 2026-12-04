"""Schema for the world configuration: the apartment layout, objects and failures.

The apartment is a grid of cells. Column numbers (x) grow to the right and
row numbers (y) grow downward, both starting at 0.

    * A room is a rectangle of floor cells.
    * Any cell that is not in a room is a wall.
    * A door is one wall cell that touches a cell of each of the two rooms
      it connects. Closed doors cannot be walked through.

Step 2 (the grid world) reads a WorldConfig and builds the apartment from it.
The same config plus the same seed must always give exactly the same episode.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from carefetch.schemas.common import RESERVED_NAMES, EntityName, Probability, StepNumber


class WorldModel(BaseModel):
    """Base model that rejects unknown fields, so typos in a config file are caught."""

    model_config = ConfigDict(extra="forbid")


class GridCell(WorldModel):
    """One cell of the grid."""

    column: int = Field(ge=0, description="x position, counted from the left.")
    row: int = Field(ge=0, description="y position, counted from the top.")


class Room(WorldModel):
    """A rectangular room. top_left is the room's own top-left floor cell."""

    name: EntityName
    top_left: GridCell
    width: int = Field(ge=1, description="Number of columns.")
    height: int = Field(ge=1, description="Number of rows.")

    def contains(self, cell: GridCell) -> bool:
        """Return True if the cell is a floor cell of this room."""
        inside_columns = self.top_left.column <= cell.column < self.top_left.column + self.width
        inside_rows = self.top_left.row <= cell.row < self.top_left.row + self.height
        return inside_columns and inside_rows

    def floor_cells(self) -> list[GridCell]:
        """List every floor cell of this room, row by row."""
        return [
            GridCell(column=column_index, row=row_index)
            for row_index in range(self.top_left.row, self.top_left.row + self.height)
            for column_index in range(self.top_left.column, self.top_left.column + self.width)
        ]


class Door(WorldModel):
    """A door between two rooms."""

    name: EntityName
    room_a: EntityName
    room_b: EntityName
    cell: GridCell = Field(description="The wall cell where the door sits.")
    is_open: bool = True


class WorldObject(WorldModel):
    """A household item the robot can fetch."""

    name: EntityName
    start_room: EntityName


class PerceptionSettings(WorldModel):
    """How noisy scan_room is."""

    detection_probability: Probability = Field(
        default=0.9, description="Chance that scan_room sees an object that really is in the room."
    )
    false_positive_probability: Probability = Field(
        default=0.05, description="Chance that scan_room reports an object that is not in the room."
    )


class ManipulationSettings(WorldModel):
    """How reliable pick is when no failure is injected."""

    grasp_success_probability: Probability = Field(
        default=0.95, description="Chance that pick works on a normal attempt."
    )


# The four failure types tested in experiment E2.
FailureType = Literal["object_moved", "door_blocked", "failed_pick", "false_observation"]


class FailureInjector(WorldModel):
    """One planned failure. It fires once, at trigger_step.

    What each failure type needs:
        object_moved      : target_name = object, destination_room = where it goes
        door_blocked      : target_name = door (the door closes)
        failed_pick       : target_name = object (the next pick of it fails)
        false_observation : target_name = object, destination_room = the room
                            the next scan wrongly reports it in
    """

    failure_type: FailureType
    trigger_step: StepNumber
    target_name: EntityName
    destination_room: EntityName | None = None

    @model_validator(mode="after")
    def check_destination_is_given_when_needed(self) -> "FailureInjector":
        needs_destination = self.failure_type in ("object_moved", "false_observation")
        if needs_destination and self.destination_room is None:
            raise ValueError(f"{self.failure_type} needs a destination_room")
        if not needs_destination and self.destination_room is not None:
            raise ValueError(f"{self.failure_type} does not use destination_room")
        return self


class WorldConfig(WorldModel):
    """Everything needed to build one apartment for one episode."""

    seed: int = Field(description="Random seed. Same seed and config always give the same episode.")
    grid_width: int = Field(ge=1, le=100)
    grid_height: int = Field(ge=1, le=100)
    rooms: list[Room] = Field(min_length=1)
    doors: list[Door] = Field(default_factory=list)
    objects: list[WorldObject] = Field(default_factory=list)
    robot_start_room: EntityName
    human_room: EntityName = Field(description="The room where the person waits for deliveries.")
    perception: PerceptionSettings = Field(default_factory=PerceptionSettings)
    manipulation: ManipulationSettings = Field(default_factory=ManipulationSettings)
    failure_injectors: list[FailureInjector] = Field(default_factory=list)

    # ------------------------------------------------------------------
    # Helper lookups
    # ------------------------------------------------------------------

    def room_names(self) -> set[str]:
        return {room.name for room in self.rooms}

    def object_names(self) -> set[str]:
        return {world_object.name for world_object in self.objects}

    def door_names(self) -> set[str]:
        return {door.name for door in self.doors}

    def room_by_name(self, room_name: str) -> Room:
        for room in self.rooms:
            if room.name == room_name:
                return room
        raise KeyError(f"no room called '{room_name}'")

    # ------------------------------------------------------------------
    # Checks that need the whole config (run automatically on load)
    # ------------------------------------------------------------------

    @model_validator(mode="after")
    def check_names(self) -> "WorldConfig":
        all_names = (
            [room.name for room in self.rooms]
            + [door.name for door in self.doors]
            + [world_object.name for world_object in self.objects]
        )
        # Every name must be unique, across rooms, doors and objects together.
        repeated_names = {name for name in all_names if all_names.count(name) > 1}
        if repeated_names:
            raise ValueError(f"names used more than once: {sorted(repeated_names)}")
        # "human" and "robot" are special place names, so nothing may use them.
        clashing_names = RESERVED_NAMES.intersection(all_names)
        if clashing_names:
            raise ValueError(f"these names are reserved: {sorted(clashing_names)}")
        return self

    @model_validator(mode="after")
    def check_rooms_fit_and_do_not_overlap(self) -> "WorldConfig":
        cell_owner: dict[tuple[int, int], str] = {}
        for room in self.rooms:
            room_right_edge = room.top_left.column + room.width
            room_bottom_edge = room.top_left.row + room.height
            if room_right_edge > self.grid_width or room_bottom_edge > self.grid_height:
                raise ValueError(f"room '{room.name}' does not fit inside the grid")
            for floor_cell in room.floor_cells():
                cell_position = (floor_cell.column, floor_cell.row)
                if cell_position in cell_owner:
                    raise ValueError(f"rooms '{cell_owner[cell_position]}' and '{room.name}' overlap")
                cell_owner[cell_position] = room.name
        return self

    @model_validator(mode="after")
    def check_doors(self) -> "WorldConfig":
        known_rooms = self.room_names()
        for door in self.doors:
            for room_name in (door.room_a, door.room_b):
                if room_name not in known_rooms:
                    raise ValueError(f"door '{door.name}' uses unknown room '{room_name}'")
            if door.room_a == door.room_b:
                raise ValueError(f"door '{door.name}' must connect two different rooms")
            if door.cell.column >= self.grid_width or door.cell.row >= self.grid_height:
                raise ValueError(f"door '{door.name}' is outside the grid")
            # The door must sit in a wall, not on a floor cell.
            for room in self.rooms:
                if room.contains(door.cell):
                    raise ValueError(f"door '{door.name}' sits inside room '{room.name}'")
            # The door must touch both of its rooms (up, down, left or right).
            for room_name in (door.room_a, door.room_b):
                if not self._cell_touches_room(door.cell, self.room_by_name(room_name)):
                    raise ValueError(f"door '{door.name}' does not touch room '{room_name}'")
        return self

    @model_validator(mode="after")
    def check_every_room_is_reachable(self) -> "WorldConfig":
        # Walk from the first room through doors (open or closed) and make sure
        # we can reach every room. A closed door can be opened by the world later,
        # but a room with no door at all could never be reached.
        rooms_to_visit = [self.rooms[0].name]
        reached_rooms = {self.rooms[0].name}
        while rooms_to_visit:
            current_room = rooms_to_visit.pop()
            for door in self.doors:
                if current_room in (door.room_a, door.room_b):
                    other_room = door.room_b if current_room == door.room_a else door.room_a
                    if other_room not in reached_rooms:
                        reached_rooms.add(other_room)
                        rooms_to_visit.append(other_room)
        unreachable_rooms = self.room_names() - reached_rooms
        if unreachable_rooms:
            raise ValueError(f"these rooms have no door path to the rest: {sorted(unreachable_rooms)}")
        return self

    @model_validator(mode="after")
    def check_references(self) -> "WorldConfig":
        known_rooms = self.room_names()
        for world_object in self.objects:
            if world_object.start_room not in known_rooms:
                raise ValueError(f"object '{world_object.name}' starts in unknown room '{world_object.start_room}'")
        for label, room_name in (("robot_start_room", self.robot_start_room), ("human_room", self.human_room)):
            if room_name not in known_rooms:
                raise ValueError(f"{label} '{room_name}' is not a room")
        for injector in self.failure_injectors:
            # Doors are targeted by door_blocked; every other failure targets an object.
            if injector.failure_type == "door_blocked":
                valid_targets = self.door_names()
            else:
                valid_targets = self.object_names()
            if injector.target_name not in valid_targets:
                raise ValueError(f"{injector.failure_type} targets unknown '{injector.target_name}'")
            if injector.destination_room is not None and injector.destination_room not in known_rooms:
                raise ValueError(f"{injector.failure_type} uses unknown room '{injector.destination_room}'")
        return self

    @staticmethod
    def _cell_touches_room(cell: GridCell, room: Room) -> bool:
        """Return True if a neighbour of the cell (up, down, left, right) is in the room."""
        neighbour_offsets = [(0, -1), (0, 1), (-1, 0), (1, 0)]
        for column_offset, row_offset in neighbour_offsets:
            neighbour_column = cell.column + column_offset
            neighbour_row = cell.row + row_offset
            if neighbour_column < 0 or neighbour_row < 0:
                continue
            if room.contains(GridCell(column=neighbour_column, row=neighbour_row)):
                return True
        return False
