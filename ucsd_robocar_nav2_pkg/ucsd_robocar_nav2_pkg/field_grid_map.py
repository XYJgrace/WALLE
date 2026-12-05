"""Hardware-independent state and geometry for the WALLE field mapper."""

from bisect import bisect_left
from collections import deque
from dataclasses import dataclass
import math


# Must match CLASS_NAMES in oak_yolo_publisher.py (verify against the model).
CLASS_ID_TO_GRID = {
    '0': 1, 'upright_cone': 1,
    '1': 2, 'fallen_cone': 2,
    '2': 3, 'golf_ball': 3,
}
PRIORITY = {0: 0, 1: 1, 3: 2, 2: 3}


def normalized_quaternion(x, y, z, w):
    """Reject invalid orientations and normalize a quaternion."""
    if not all(math.isfinite(v) for v in (x, y, z, w)):
        raise ValueError('Quaternion must be finite.')
    norm = math.hypot(x, y, z, w)
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError('Quaternion must have a finite, nonzero norm.')
    return tuple(v / norm for v in (x, y, z, w))


def quaternion_yaw(x, y, z, w):
    """Get yaw from an odometry orientation."""
    x, y, z, w = normalized_quaternion(x, y, z, w)
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def transform_point(point, translation, rotation):
    """Rotate and translate a 3D point, including optical-frame rotations."""
    if not all(math.isfinite(v) for v in (*point, *translation)):
        raise ValueError('Point and translation must be finite.')
    qx, qy, qz, qw = normalized_quaternion(*rotation)
    x, y, z = point
    # q * point * inverse(q), expressed as two cross products.
    tx = 2 * (qy * z - qz * y)
    ty = 2 * (qz * x - qx * z)
    tz = 2 * (qx * y - qy * x)
    return (
        x + qw * tx + qy * tz - qz * ty + translation[0],
        y + qw * ty + qz * tx - qx * tz + translation[1],
        z + qw * tz + qx * ty - qy * tx + translation[2],
    )


@dataclass(frozen=True)
class PoseSample:
    """A measured robot pose in the fixed odometry frame."""

    stamp_ns: int
    x: float
    y: float
    yaw: float


class FieldGridMap:
    """Associate detections with measured, time-aligned poses."""

    def __init__(self, cell_size=1.0, confidence_threshold=0.60,
                 pose_tolerance=0.25, mapping_mode='observations'):
        for name, value in (
            ('cell_size', cell_size), ('pose_tolerance', pose_tolerance),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive.')
        if not math.isfinite(confidence_threshold) or not 0 <= confidence_threshold <= 1:
            raise ValueError('confidence_threshold must be between 0 and 1.')
        if mapping_mode not in ('observations', 'spatial'):
            raise ValueError('mapping_mode must be observations or spatial.')
        self.cell_size = cell_size
        self.confidence_threshold = confidence_threshold
        self.pose_tolerance_ns = round(pose_tolerance * 1e9)
        self.mapping_mode = mapping_mode
        self.frame_id = None
        self.initial_pose = None
        # Bounded history; no integration of assumed speeds or callback timing.
        self.poses = deque(maxlen=2000)
        self.grid = {}
        self.visited = set()

    def cell_at(self, x, y):
        """Convert metric coordinates to a cell, including negative positions."""
        if not all(math.isfinite(v) for v in (x, y)):
            raise ValueError('Position must be finite.')
        return math.floor(x / self.cell_size), math.floor(y / self.cell_size)

    def add_pose(self, stamp_ns, frame_id, x, y, yaw):
        """Accept ordered odometry without mixing reference frames."""
        if stamp_ns <= 0 or not frame_id:
            return False
        if not all(math.isfinite(v) for v in (x, y, yaw)):
            return False
        if self.frame_id is not None and frame_id != self.frame_id:
            return False
        if self.poses and stamp_ns <= self.poses[-1].stamp_ns:
            return False
        sample = PoseSample(stamp_ns, x, y, yaw)
        self.frame_id = frame_id
        if self.initial_pose is None:
            self.initial_pose = sample
        self.poses.append(sample)
        cell = self.cell_at(x, y)
        self.visited.add(cell)
        self.grid.setdefault(cell, 0)
        return True

    def pose_at(self, stamp_ns):
        """Interpolate nearby samples; reject missing or stale odometry."""
        if stamp_ns <= 0 or not self.poses:
            return None
        samples = list(self.poses)
        index = bisect_left([p.stamp_ns for p in samples], stamp_ns)
        if index < len(samples) and samples[index].stamp_ns == stamp_ns:
            return samples[index]
        before = samples[index - 1] if index else None
        after = samples[index] if index < len(samples) else None
        if before is not None and after is not None:
            if max(stamp_ns - before.stamp_ns,
                   after.stamp_ns - stamp_ns) > self.pose_tolerance_ns:
                return None
            ratio = (stamp_ns - before.stamp_ns) / (after.stamp_ns - before.stamp_ns)
            turn = math.atan2(math.sin(after.yaw - before.yaw),
                              math.cos(after.yaw - before.yaw))
            return PoseSample(
                stamp_ns,
                before.x + ratio * (after.x - before.x),
                before.y + ratio * (after.y - before.y),
                before.yaw + ratio * turn,
            )
        nearest = before if before is not None else after
        if abs(nearest.stamp_ns - stamp_ns) <= self.pose_tolerance_ns:
            return nearest
        return None

    def best_class(self, results):
        """Choose one recognized hypothesis per object before cell priority."""
        best = None
        for class_id, confidence in results:
            value = CLASS_ID_TO_GRID.get(str(class_id))
            if value is None or not math.isfinite(confidence):
                continue
            if not self.confidence_threshold <= confidence <= 1:
                continue
            if best is None or confidence > best[1]:
                best = (value, confidence)
        return best

    def record(self, stamp_ns, results, object_xy=None):
        """Record an observation cell or an explicitly localized object."""
        pose = self.pose_at(stamp_ns)
        best = self.best_class(results)
        if pose is None or best is None:
            return False
        if self.mapping_mode == 'spatial':
            if object_xy is None:
                return False
            cell = self.cell_at(*object_xy)
        else:
            cell = self.cell_at(pose.x, pose.y)
        value, _ = best
        previous = self.grid.get(cell, 0)
        if PRIORITY[value] > PRIORITY[previous]:
            self.grid[cell] = value
        return True

    def metadata(self):
        """Describe coordinate and observation semantics explicitly in JSON."""
        last = self.poses[-1] if self.poses else None
        return {
            'cell_size_m': self.cell_size,
            'frame_id': self.frame_id,
            'mapping_mode': self.mapping_mode,
            'grid_semantics': (
                'classes seen from robot cells; object positions are unknown'
                if self.mapping_mode == 'observations'
                else 'object positions transformed into the fixed odometry frame'
            ),
            'position_source': 'measured_odometry',
            'initial_position': (
                [self.initial_pose.x, self.initial_pose.y]
                if self.initial_pose else None
            ),
            'final_position': [last.x, last.y] if last else None,
            'final_heading_rad': last.yaw if last else None,
            'grid': {f'{c},{r}': v for (c, r), v in sorted(self.grid.items())},
            'visited_cells': [list(cell) for cell in sorted(self.visited)],
            'class_values': {
                '0': 'visited; no accepted detection',
                '1': 'upright_cone', '2': 'fallen_cone', '3': 'golf_ball',
            },
            'csv_blank': 'unvisited; no accepted detection',
        }
