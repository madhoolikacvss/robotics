"""Generate a tag-map-based serpentine coverage route."""

import math

from .map_geometry import (
    ROBOT_SIDE,
    USABLE_WORKSPACE,
    WALL_CENTER_CLEARANCE,
)


# Leave lane overlap so modest tracking error is less likely to create gaps.
LANE_SPACING = 0.8 * ROBOT_SIDE


def generate_coverage_path(workspace=USABLE_WORKSPACE, lane_spacing=LANE_SPACING, start=None, start_yaw=0.0):
    """Return (x, y, yaw) waypoints for back-and-forth horizontal passes.

    The first and last passes reach the safe inset's lower and upper edges.
    The x/y limits come from workspace tag poses through map_geometry; no
    route coordinates or room dimensions are hardcoded here.
    """
    if not math.isfinite(lane_spacing) or lane_spacing <= 0.0:
        raise ValueError('Lane spacing must be positive and finite.')

    if start is None:
        first_x, first_y, first_yaw = workspace.x_min, workspace.y_min, 0.0
    else:
        first_x, first_y = start
        first_yaw = start_yaw
        if not (workspace.x_min <= first_x <= workspace.x_max and workspace.y_min <= first_y <= workspace.y_max):
            raise ValueError('Start pose must be inside the usable workspace.')
    lane_count = max(1, math.ceil((workspace.y_max - first_y) / lane_spacing))
    actual_spacing = (workspace.y_max - first_y) / lane_count
    points = [(first_x, first_y)]
    first_end = workspace.x_max if first_x <= (workspace.x_min + workspace.x_max) / 2 else workspace.x_min
    if not math.isclose(first_x, first_end):
        points.append((first_end, first_y))
    for lane in range(1, lane_count + 1):
        y = first_y + lane * actual_spacing
        side_x = workspace.x_min if math.isclose(points[-1][0], workspace.x_max) else workspace.x_max
        points.extend(((points[-1][0], y), (side_x, y)))

    waypoints = []
    for index, (x, y) in enumerate(points):
        if index + 1 < len(points):
            next_x, next_y = points[index + 1]
            yaw = math.atan2(next_y - y, next_x - x)
        elif index > 0:
            previous_x, previous_y = points[index - 1]
            yaw = math.atan2(y - previous_y, x - previous_x)
        else:
            yaw = 0.0
        if index == 0 and start is not None:
            yaw = first_yaw
        waypoints.append((x, y, yaw))
    return waypoints


def route_length(waypoints):
    """Return total Euclidean distance along the generated waypoint route."""
    return sum(
        math.hypot(current[0] - previous[0], current[1] - previous[1])
        for previous, current in zip(waypoints, waypoints[1:])
    )


def main():
    waypoints = generate_coverage_path()
    print(
        f'Workspace bounds from tags: '
        f'x=[{USABLE_WORKSPACE.x_min:.3f}, {USABLE_WORKSPACE.x_max:.3f}] m, '
        f'y=[{USABLE_WORKSPACE.y_min:.3f}, {USABLE_WORKSPACE.y_max:.3f}] m'
    )
    print(
        f'Wall center clearance: {WALL_CENTER_CLEARANCE:.4f} m; lane spacing: '
        f'{LANE_SPACING:.3f} m; route length: {route_length(waypoints):.3f} m'
    )
    for index, (x, y, yaw) in enumerate(waypoints):
        print(f'{index:02d}: x={x:.3f} m, y={y:.3f} m, yaw={yaw:.3f} rad')


if __name__ == '__main__':
    main()
