#!/usr/bin/env python3
"""Plot the HW5 generated coverage route with the logged robot trajectory.

Usage: python3 plot_pos.py [hw5_robot_position.csv]
"""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.path import Path as PolygonPath

sys.path.insert(0, str(Path(__file__).resolve().parent / 'hw5'))
from hw5.coverage_path import generate_coverage_path, route_length
from hw5.map_geometry import USABLE_WORKSPACE, WORKSPACE
from hw5.tag_map import WORKSPACE_TAGS

PLOT_INTERVAL = 0.5
SMOOTHING_WINDOW = 10  # pose samples; centered to avoid shifting the route
FT_TO_M = 0.3048
# ROBOT_LENGTH = 0.63 * FT_TO_M
# ROBOT_WIDTH = 0.56 * FT_TO_M
ROBOT_LENGTH = 0.045
ROBOT_WIDTH = 0.045
COVERAGE_GRID_RESOLUTION = 0.01


def load_csv(path):
    """Load timestamp and estimated x/y coordinates from a pose CSV."""
    timestamps, xs, ys, yaws = [], [], [], []
    with open(path, newline='', encoding='utf-8') as file:
        for row in csv.DictReader(file):
            timestamps.append(float(row['timestamp_sec']))
            xs.append(float(row['x']))
            ys.append(float(row['y']))
            yaws.append(float(row['yaw_rad']))
    return tuple(np.asarray(values) for values in (timestamps, xs, ys, yaws))


def subsample_by_time(ts, xs, ys, interval):
    if not len(ts):
        return ts, xs, ys
    keep = [0]
    last_t = ts[0]
    for index in range(1, len(ts)):
        if ts[index] - last_t >= interval:
            keep.append(index)
            last_t = ts[index]
    if keep[-1] != len(ts) - 1:
        keep.append(len(ts) - 1)
    keep = np.asarray(keep, dtype=int)
    return ts[keep], xs[keep], ys[keep]


def smooth_pose(xs, ys, yaws, window=SMOOTHING_WINDOW):
    """Centered moving average for position and wrap-safe yaw smoothing."""
    if window <= 1 or len(xs) < 2:
        return xs, ys, yaws
    window = min(window, len(xs) if len(xs) % 2 else len(xs) - 1)
    if window <= 1:
        return xs, ys, yaws
    half = window // 2
    kernel = np.ones(window, dtype=float) / window

    def smooth(values):
        padded = np.pad(values, (half, half), mode='edge')
        return np.convolve(padded, kernel, mode='valid')

    smooth_yaw = np.arctan2(smooth(np.sin(yaws)), smooth(np.cos(yaws)))
    return smooth(xs), smooth(ys), smooth_yaw


def robot_corners(x, y, yaw):
    """Corners of the oriented 0.63 ft by 0.56 ft robot footprint."""
    forward = np.array([np.cos(yaw), np.sin(yaw)]) * ROBOT_LENGTH / 2
    side = np.array([-np.sin(yaw), np.cos(yaw)]) * ROBOT_WIDTH / 2
    center = np.array([x, y])
    return np.array([
        center + forward + side,
        center + forward - side,
        center - forward - side,
        center - forward + side,
    ])


def swept_footprint_polygons(xs, ys, yaws):
    """Approximate the swept area with footprints and corner-joining quads."""
    corners = [robot_corners(x, y, yaw) for x, y, yaw in zip(xs, ys, yaws)]
    polygons = list(corners)
    for previous, current in zip(corners, corners[1:]):
        for index in range(4):
            next_index = (index + 1) % 4
            polygons.append(np.array([
                previous[index], previous[next_index],
                current[next_index], current[index],
            ]))
    return polygons


def calculate_covered_areas(polygons):
    """Estimate swept area within the planner inset and physical workspace."""
    width = WORKSPACE.x_max - WORKSPACE.x_min
    height = WORKSPACE.y_max - WORKSPACE.y_min
    columns = int(np.ceil(width / COVERAGE_GRID_RESOLUTION))
    rows = int(np.ceil(height / COVERAGE_GRID_RESOLUTION))
    cell_width = width / columns
    cell_height = height / rows
    x_centers = WORKSPACE.x_min + (np.arange(columns) + 0.5) * cell_width
    y_centers = WORKSPACE.y_min + (np.arange(rows) + 0.5) * cell_height
    covered = np.zeros((rows, columns), dtype=bool)

    for polygon in polygons:
        min_x, min_y = polygon.min(axis=0)
        max_x, max_y = polygon.max(axis=0)
        col_start = np.searchsorted(x_centers, min_x, side='left')
        col_end = np.searchsorted(x_centers, max_x, side='right')
        row_start = np.searchsorted(y_centers, min_y, side='left')
        row_end = np.searchsorted(y_centers, max_y, side='right')
        if col_start >= col_end or row_start >= row_end:
            continue

        x_slice = x_centers[col_start:col_end]
        y_slice = y_centers[row_start:row_end]
        grid_x, grid_y = np.meshgrid(x_slice, y_slice)
        points = np.column_stack((grid_x.ravel(), grid_y.ravel()))
        polygon_mask = PolygonPath(polygon).contains_points(points)
        covered[row_start:row_end, col_start:col_end] |= polygon_mask.reshape(
            grid_x.shape
        )

    inner_mask = (
        (x_centers[None, :] >= USABLE_WORKSPACE.x_min)
        & (x_centers[None, :] <= USABLE_WORKSPACE.x_max)
        & (y_centers[:, None] >= USABLE_WORKSPACE.y_min)
        & (y_centers[:, None] <= USABLE_WORKSPACE.y_max)
    )
    cell_area = cell_width * cell_height
    inner_covered = np.count_nonzero(covered & inner_mask) * cell_area
    total_covered = np.count_nonzero(covered) * cell_area
    inner_area = (
        (USABLE_WORKSPACE.x_max - USABLE_WORKSPACE.x_min)
        * (USABLE_WORKSPACE.y_max - USABLE_WORKSPACE.y_min)
    )
    total_area = width * height
    return inner_covered, inner_area, total_covered, total_area


def main():
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('hw5_robot_position.csv')
    ts, xs, ys, yaws = load_csv(csv_path)
    if not len(ts):
        raise ValueError(f'No pose samples found in {csv_path}')
    xs_smooth, ys_smooth, yaws_smooth = smooth_pose(xs, ys, yaws)
    ts_plot, xs_plot, ys_plot = subsample_by_time(
        ts, xs_smooth, ys_smooth, PLOT_INTERVAL
    )

    # Runtime planning starts from the first localized pose. Use the first
    # logged pose here to make the plotted route match this run's placement.
    start_pose = (float(xs[0]), float(ys[0]))
    try:
        waypoints = generate_coverage_path(start=start_pose)
        for index, (x, y, yaw) in enumerate(waypoints):
            print(f'Waypoint {index:02d}: x={x:.3f}, y={y:.3f}, yaw={yaw:.3f} rad')
    except ValueError:
        print('First logged pose is outside the safe inset; plotting the '
              'tag-derived coverage route from the inset corner instead.')
        waypoints = generate_coverage_path()

    route_x = [point[0] for point in waypoints]
    route_y = [point[1] for point in waypoints]
    footprint_polygons = swept_footprint_polygons(
        xs_smooth, ys_smooth, yaws_smooth
    )
    inner_covered, inner_area, total_covered, total_area = (
        calculate_covered_areas(footprint_polygons)
    )
    print(
        f'Covered inner design area: {inner_covered:.3f} m² / '
        f'{inner_area:.3f} m² ({inner_covered / inner_area:.1%})'
    )
    print(
        f'Covered wall-to-wall area: {total_covered:.3f} m² / '
        f'{total_area:.3f} m² ({total_covered / total_area:.1%})'
    )
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.add_patch(plt.Rectangle(
        (WORKSPACE.x_min, WORKSPACE.y_min),
        WORKSPACE.x_max - WORKSPACE.x_min,
        WORKSPACE.y_max - WORKSPACE.y_min,
        facecolor='#edf0f3', edgecolor='#334155', linewidth=2,
        label='Physical workspace from tags',
    ))
    ax.add_patch(plt.Rectangle(
        (USABLE_WORKSPACE.x_min, USABLE_WORKSPACE.y_min),
        USABLE_WORKSPACE.x_max - USABLE_WORKSPACE.x_min,
        USABLE_WORKSPACE.y_max - USABLE_WORKSPACE.y_min,
        facecolor='white', edgecolor='#dc2626', linestyle='--',
        linewidth=1.6, label='Planner safe inset (26.55 cm)',
    ))
    ax.plot(route_x, route_y, '-o', color='tab:blue', linewidth=2,
            markersize=4, label='HW5 coverage route')
    footprint_collection = PolyCollection(
        footprint_polygons,
        facecolors='#f97316', edgecolors='none', alpha=0.28, zorder=2,
    )
    ax.add_collection(footprint_collection)
    ax.plot([], [], color='#f97316', linewidth=8, alpha=0.35,
            label='Area swept by effective 4.5 cm × 4.5 cm robot')
    ax.plot(xs_plot, ys_plot, '-', color='tab:red', linewidth=1.2,
            alpha=0.65, label=f'Smoothed trajectory ({SMOOTHING_WINDOW}-sample mean)')
    ax.scatter(xs_plot, ys_plot, color='tab:red', s=18, zorder=3)
    ax.scatter(xs[0], ys[0], marker='s', s=75, color='green',
               zorder=4, label='Logged start')
    ax.scatter(xs[-1], ys[-1], marker='X', s=90, color='black',
               zorder=4, label='Logged end')

    tag_x = [tag['pose'][0] for tag in WORKSPACE_TAGS.values()]
    tag_y = [tag['pose'][1] for tag in WORKSPACE_TAGS.values()]
    ax.scatter(tag_x, tag_y, marker='s', color='#ea580c', s=35,
               zorder=5, label='AprilTags')
    for tag_id, tag in WORKSPACE_TAGS.items():
        ax.annotate(tag_id, tag['pose'][:2], xytext=(3, 3),
                    textcoords='offset points', fontsize=8)

    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_title(
        f'HW5 coverage route ({route_length(waypoints):.2f} m) '
        'and robot trajectory'
    )
    ax.grid(True, linestyle='--', alpha=0.35)
    ax.set_xlim(WORKSPACE.x_min - 0.15, WORKSPACE.x_max + 0.15)
    ax.set_ylim(WORKSPACE.y_min - 0.15, WORKSPACE.y_max + 0.15)
    ax.legend(loc='best', fontsize=8)
    fig.tight_layout()
    output = Path('hw5_trajectory_plot.png')
    fig.savefig(output, dpi=160)
    print(f'Loaded {len(ts)} samples; plotted {len(ts_plot)} trajectory points.')
    print(f'Saved plot to {output.resolve()}')
    plt.show()


if __name__ == '__main__':
    main()
