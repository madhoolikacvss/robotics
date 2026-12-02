"""Known workspace AprilTag poses, copied from the HW4 workspace map.

Pose format is (x, y, z, roll, pitch, yaw), in meters and radians. The
coordinates are the existing HW4 measurements/placeholders; update them after
measuring the HW5 room. Three tags are listed on each wall. The four added
poses are placeholders on their respective wall planes. This file contains
workspace tags only; there is no obstacle tag group in HW5.
"""

import math


WORKSPACE_TAGS = {
    'tag_8': {'side': 'right', 'pose': (2.44, 0.37, 0.15, math.pi / 2, 0.0, -math.pi / 2)},
    'tag_9': {'side': 'right', 'pose': (2.44, 2.63, 0.15, math.pi / 2, 0.0, -math.pi / 2)},
    'tag_10': {'side': 'right', 'pose': (2.44, 1.55, 0.15, math.pi / 2, 0.0, -math.pi / 2)},
    'tag_4': {'side': 'bottom', 'pose': (1.16, 0.0, 0.15, math.pi / 2, 0.0, math.pi)},
    'tag_5': {'side': 'bottom', 'pose': (1.38, 0.0, 0.15, math.pi / 2, 0.0, math.pi)},
    'tag_6': {'side': 'bottom', 'pose': (0.26, 0.0, 0.15, math.pi / 2, 0.0, math.pi)},
    'tag_0': {'side': 'top', 'pose': (0.35, 3.05, 0.15, math.pi / 2, 0.0, 0.0)},
    'tag_1': {'side': 'top', 'pose': (1.25, 3.10, 0.15, math.pi / 2, 0.0, 0.0)},
    'tag_7': {'side': 'top', 'pose': (2.11, 3.10, 0.15, math.pi / 2, 0.0, 0.0)},
    'tag_3': {'side': 'left', 'pose': (0.045, 0.93, 0.15, math.pi / 2, 0.0, math.pi / 2)},
    'tag_12': {'side': 'left', 'pose': (0.0, 2.63, 0.15, math.pi / 2, 0.0, math.pi / 2)},
    'tag_11': {'side': 'left', 'pose': (0.0, 0.31, 0.15, math.pi / 2, 0.0, math.pi / 2)},
}

TAG_POSES_WORLD = {
    tag_id: details['pose'] for tag_id, details in WORKSPACE_TAGS.items()
}


def planar_tag_pose(pose):
    """Project the tag's +z normal into the world xy plane for HW3's EKF."""
    x, y, z, roll, pitch, yaw = pose
    normal_x = (math.cos(yaw) * math.sin(pitch) * math.cos(roll)
                + math.sin(yaw) * math.sin(roll))
    normal_y = (math.sin(yaw) * math.sin(pitch) * math.cos(roll)
                - math.cos(yaw) * math.sin(roll))
    if math.hypot(normal_x, normal_y) < 1e-6:
        raise ValueError('The planar localizer needs upright, side-facing tags.')
    return x, y, math.atan2(normal_y, normal_x)
