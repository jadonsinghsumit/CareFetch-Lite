"""Check A* against an independent breadth-first shortest-path oracle."""

from collections import deque

import pytest

from carefetch.world.navigation import astar


def bfs_distance(start, goal, cells):
    queue = deque([(start, 0)])
    seen = {start}
    while queue:
        (x, y), cost = queue.popleft()
        if (x, y) == goal:
            return cost
        for cell in ((x-1, y), (x+1, y), (x, y-1), (x, y+1)):
            if cell in cells and cell not in seen:
                seen.add(cell)
                queue.append((cell, cost+1))
    return None


def test_astar_matches_bfs_across_obstacles_and_disconnected_regions():
    cells = {(x, y) for x in range(7) for y in range(6)}
    cells -= {(3, y) for y in range(5)} | {(6, 1), (5, 0)}
    for start in sorted(cells):
        for goal in sorted(cells):
            path = astar(start, goal, cells)
            expected = bfs_distance(start, goal, cells)
            if expected is None:
                assert path is None
            else:
                assert path[0] == start and path[-1] == goal
                assert len(path)-1 == expected
                assert all(cell in cells for cell in path)
                assert all(abs(a[0]-b[0])+abs(a[1]-b[1]) == 1 for a, b in zip(path, path[1:]))
                assert astar(start, goal, cells) == path


@pytest.mark.parametrize('start,goal', [((-1, 0), (0, 0)), ((0, 0), (2, 2))])
def test_non_floor_endpoint_has_no_path(start, goal):
    assert astar(start, goal, {(0, 0)}) is None
