"""Generate a tag-map-based inward rectangular spiral coverage route."""

import math

from .map_geometry import (
    USABLE_WORKSPACE,
    WALL_CENTER_CLEARANCE,
)


# Coil-to-coil centerline spacing. The vacuum width is 0.168 m,
# so 0.151 m spacing gives about 10% nominal overlap between tracks.
LANE_SPACING = 0.151


def generate_coverage_path(workspace=USABLE_WORKSPACE, lane_spacing=LANE_SPACING, start=None, start_yaw=0.0):
    """Return (x, y, yaw) waypoints for a coiled, inward spiral.

    The route begins at ``start`` when supplied, follows the lower edge toward
    the right, then coils inward with tag-derived bounds and overlapping lanes.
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
    points = [(first_x, first_y)]
    left, right = workspace.x_min, workspace.x_max
    bottom, top = workspace.y_min, workspace.y_max
    points.extend(((right, first_y), (right, top), (left, top),
                   (left, bottom + lane_spacing)))

    while (right - left > 2.0 * lane_spacing
           and top - bottom > 2.0 * lane_spacing):
        left += lane_spacing
        right -= lane_spacing
        bottom += lane_spacing
        top -= lane_spacing
        points.extend(((right, bottom), (right, top), (left, top),
                       (left, bottom + lane_spacing)))

    # Finish through the remaining center strip instead of leaving a hole.
    center_x = 0.5 * (left + right)
    center_y = 0.5 * (bottom + top)
    if math.hypot(points[-1][0] - center_x, points[-1][1] - center_y) > 1e-6:
        points.append((center_x, center_y))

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

        print(f'Waypoint!!!!!!!!!!!!!!!1 {index:02d}: x={x:.3f}, y={y:.3f}, yaw={yaw:.3f} rad')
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
