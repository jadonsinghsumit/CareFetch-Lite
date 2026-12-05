"""Four-connected A* with Manhattan distance and deterministic tie breaking."""

from heapq import heappop, heappush

Cell = tuple[int, int]


def astar(start: Cell, goal: Cell, walkable: set[Cell]) -> tuple[Cell, ...] | None:
    """Return a shortest path including both endpoints, or None if unreachable."""
    if start not in walkable or goal not in walkable:
        return None

    # Queue entries contain estimated total distance, distance traveled and cell.
    start_estimate = abs(start[0] - goal[0]) + abs(start[1] - goal[1])
    frontier = [(start_estimate, 0, start)]
    costs = {start: 0}
    parents: dict[Cell, Cell] = {}
    while frontier:
        _, cost, cell = heappop(frontier)
        if cost != costs[cell]:
            continue
        if cell == goal:
            path = [cell]
            while cell in parents:
                cell = parents[cell]
                path.append(cell)
            return tuple(reversed(path))
        x, y = cell
        for neighbour in ((x, y - 1), (x - 1, y), (x + 1, y), (x, y + 1)):
            new_cost = cost + 1
            if neighbour in walkable and new_cost < costs.get(neighbour, float("inf")):
                costs[neighbour] = new_cost
                parents[neighbour] = cell
                remaining_distance = abs(neighbour[0] - goal[0]) + abs(neighbour[1] - goal[1])
                heappush(frontier, (new_cost + remaining_distance, new_cost, neighbour))
    return None
