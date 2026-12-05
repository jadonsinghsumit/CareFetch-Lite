"""Check A* against a simple breadth-first search, which is known to find shortest paths."""

from collections import deque

import pytest

from carefetch.world.navigation import astar


def breadth_first_distance(start_cell, goal_cell, walkable_cells):
    """Shortest number of moves from start to goal, or None if unreachable.

    Breadth-first search explores cells in order of distance, so the first
    time it reaches the goal, that distance is the shortest one.
    """
    cells_to_visit = deque([(start_cell, 0)])
    visited_cells = {start_cell}
    while cells_to_visit:
        (current_column, current_row), distance = cells_to_visit.popleft()
        if (current_column, current_row) == goal_cell:
            return distance
        neighbours = (
            (current_column - 1, current_row),
            (current_column + 1, current_row),
            (current_column, current_row - 1),
            (current_column, current_row + 1),
        )
        for neighbour_cell in neighbours:
            if neighbour_cell in walkable_cells and neighbour_cell not in visited_cells:
                visited_cells.add(neighbour_cell)
                cells_to_visit.append((neighbour_cell, distance + 1))
    return None


def cells_are_next_to_each_other(first_cell, second_cell):
    return abs(first_cell[0] - second_cell[0]) + abs(first_cell[1] - second_cell[1]) == 1


def test_astar_matches_bfs_across_obstacles_and_disconnected_regions():
    # A 7 x 6 grid with a wall down column 3 (open only at the bottom row)
    # and two extra blocked cells, so some cells cannot be reached.
    walkable_cells = {(column, row) for column in range(7) for row in range(6)}
    walkable_cells -= {(3, row) for row in range(5)} | {(6, 1), (5, 0)}

    for start_cell in sorted(walkable_cells):
        for goal_cell in sorted(walkable_cells):
            path = astar(start_cell, goal_cell, walkable_cells)
            expected_distance = breadth_first_distance(start_cell, goal_cell, walkable_cells)
            if expected_distance is None:
                assert path is None
                continue
            assert path[0] == start_cell and path[-1] == goal_cell
            assert len(path) - 1 == expected_distance
            assert all(cell in walkable_cells for cell in path)
            assert all(cells_are_next_to_each_other(first, second) for first, second in zip(path, path[1:]))
            # Asking again gives exactly the same path (deterministic tie breaking).
            assert astar(start_cell, goal_cell, walkable_cells) == path


@pytest.mark.parametrize("start_cell,goal_cell", [((-1, 0), (0, 0)), ((0, 0), (2, 2))])
def test_non_floor_endpoint_has_no_path(start_cell, goal_cell):
    assert astar(start_cell, goal_cell, {(0, 0)}) is None
