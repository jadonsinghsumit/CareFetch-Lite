"""Path finding for the robot: A* on a four-connected grid.

"Four-connected" means the robot can move up, down, left or right, but not
diagonally. A* uses the Manhattan distance (columns apart + rows apart) as its
guess of the remaining distance. On this kind of grid that guess never
overestimates, so A* always returns a shortest path.
"""

from heapq import heappop, heappush

# A cell is (column, row).
Cell = tuple[int, int]

# The four moves the robot can make, in a fixed order so ties are always
# broken the same way and paths repeat exactly: up, left, right, down.
MOVE_OFFSETS: tuple[Cell, ...] = ((0, -1), (-1, 0), (1, 0), (0, 1))


def manhattan_distance(first_cell: Cell, second_cell: Cell) -> int:
    """Number of moves between two cells if there were no walls."""
    return abs(first_cell[0] - second_cell[0]) + abs(first_cell[1] - second_cell[1])


def astar(start: Cell, goal: Cell, walkable: set[Cell]) -> tuple[Cell, ...] | None:
    """Return a shortest path from start to goal, including both ends.

    walkable is the set of cells the robot may stand on (floor cells and open
    doors). Returns None if the goal cannot be reached.
    """
    if start not in walkable or goal not in walkable:
        return None

    # Each queue entry is (estimated total distance, distance walked so far, cell).
    # heapq always hands back the entry with the smallest estimate first.
    open_queue = [(manhattan_distance(start, goal), 0, start)]
    best_distance_to = {start: 0}
    came_from: dict[Cell, Cell] = {}

    while open_queue:
        _, distance_walked, current_cell = heappop(open_queue)

        # A cell can be queued more than once. Skip the copies that were
        # queued before we found a shorter way to that cell.
        if distance_walked != best_distance_to[current_cell]:
            continue

        if current_cell == goal:
            return _rebuild_path(came_from, goal)

        current_column, current_row = current_cell
        for column_offset, row_offset in MOVE_OFFSETS:
            neighbour_cell = (current_column + column_offset, current_row + row_offset)
            new_distance = distance_walked + 1
            if neighbour_cell not in walkable:
                continue
            if new_distance >= best_distance_to.get(neighbour_cell, float("inf")):
                continue
            # We found a shorter way to this neighbour: remember it.
            best_distance_to[neighbour_cell] = new_distance
            came_from[neighbour_cell] = current_cell
            estimated_total = new_distance + manhattan_distance(neighbour_cell, goal)
            heappush(open_queue, (estimated_total, new_distance, neighbour_cell))

    # The queue ran out without reaching the goal.
    return None


def _rebuild_path(came_from: dict[Cell, Cell], goal: Cell) -> tuple[Cell, ...]:
    """Follow the came_from links back from the goal, then reverse them."""
    path_backwards = [goal]
    current_cell = goal
    while current_cell in came_from:
        current_cell = came_from[current_cell]
        path_backwards.append(current_cell)
    return tuple(reversed(path_backwards))
