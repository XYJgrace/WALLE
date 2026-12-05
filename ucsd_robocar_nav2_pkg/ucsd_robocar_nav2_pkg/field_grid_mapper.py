#!/usr/bin/env python3
"""Build a field map from measured odometry and camera detections."""

import csv
import json
import math
import os
from pathlib import Path
import tempfile

import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from vision_msgs.msg import Detection2DArray, Detection3DArray

from .field_grid_map import FieldGridMap, quaternion_yaw, transform_point


def stamp_ns(stamp):
    """Read measurement time without substituting callback arrival time."""
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def write_atomic(path, writer):
    """Replace one output file only after its new contents are complete."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='w', encoding='utf-8', newline='',
            dir=path.parent, prefix=f'.{path.name}.', delete=False,
        ) as stream:
            temporary = stream.name
            writer(stream)
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


class FieldGridMapper(Node):
    """ROS adapter for the timestamp-aware field grid."""

    def __init__(self):
        super().__init__('field_grid_mapper')
        defaults = {
            'odom_topic': '/odom',
            'detection_topic': '/walle/detections',
            'mapping_mode': 'observations',
            'cell_size': 1.0,
            'confidence_threshold': 0.60,
            'pose_tolerance': 0.25,
            'max_message_age': 1.0,
            'output_dir': '~/walle_output',
        }
        for name, default in defaults.items():
            self.declare_parameter(name, default)
        params = {name: self.get_parameter(name).value for name in defaults}
        self.map = FieldGridMap(
            cell_size=float(params['cell_size']),
            confidence_threshold=float(params['confidence_threshold']),
            pose_tolerance=float(params['pose_tolerance']),
            mapping_mode=params['mapping_mode'],
        )
        max_age = float(params['max_message_age'])
        if not math.isfinite(max_age) or max_age <= 0:
            raise ValueError('max_message_age must be finite and positive.')
        self.max_age_ns = round(max_age * 1e9)
        self.output_dir = Path(params['output_dir']).expanduser()
        self.tf_buffer = None
        self.tf_listener = None
        self.transform_exception = None
        # Spatial mode requires measured 3D object centers and TF, never pixels.
        if self.map.mapping_mode == 'spatial':
            from tf2_ros import Buffer, TransformException, TransformListener
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)
            self.transform_exception = TransformException
            message_type = Detection3DArray
        else:
            message_type = Detection2DArray
            self.get_logger().warning(
                '2D observation map: cells describe where the robot saw a '
                'class, not where the object is. Spatial mapping requires '
                'Detection3DArray plus TF.'
            )
        self.odom_sub = self.create_subscription(
            Odometry, params['odom_topic'], self.odom_callback,
            qos_profile_sensor_data,
        )
        self.detection_sub = self.create_subscription(
            message_type, params['detection_topic'], self.detection_callback,
            qos_profile_sensor_data,
        )
        self.get_logger().info(
            f"Mapper started. Odometry: {params['odom_topic']}, "
            f"detections: {params['detection_topic']}, "
            f"mode: {self.map.mapping_mode}. Waiting for measured odometry."
        )

    def valid_stamp(self, timestamp):
        """Reject unstamped, stale or future data in the ROS clock domain."""
        age = self.get_clock().now().nanoseconds - timestamp
        # Small future tolerance accommodates clock/scheduling jitter.
        return timestamp > 0 and -100_000_000 <= age <= self.max_age_ns

    def odom_callback(self, msg):
        """Use the measured fixed-frame pose, including stops and reversing."""
        timestamp = stamp_ns(msg.header.stamp)
        if not self.valid_stamp(timestamp):
            self.get_logger().warning('Ignoring stale or unstamped odometry.',
                                      throttle_duration_sec=5.0)
            return
        position = msg.pose.pose.position
        q = msg.pose.pose.orientation
        try:
            yaw = quaternion_yaw(q.x, q.y, q.z, q.w)
        except ValueError:
            self.get_logger().warning('Ignoring invalid odometry orientation.',
                                      throttle_duration_sec=5.0)
            return
        if not self.map.add_pose(
            timestamp, msg.header.frame_id, position.x, position.y, yaw,
        ):
            self.get_logger().warning(
                'Ignoring invalid, out-of-order or frame-changing odometry.',
                throttle_duration_sec=5.0,
            )

    def object_position(self, detection, array_header, timestamp):
        """Transform a measured 3D box center at its measurement timestamp."""
        source = detection.header.frame_id or array_header.frame_id
        if not source:
            raise ValueError('3D detection has no coordinate frame.')
        point = detection.bbox.center.position
        xyz = (point.x, point.y, point.z)
        if not all(math.isfinite(v) for v in xyz):
            raise ValueError('3D detection center must be finite.')
        if source == self.map.frame_id:
            return xyz[:2]
        transform = self.tf_buffer.lookup_transform(
            self.map.frame_id, source, Time(nanoseconds=timestamp),
        ).transform
        t, q = transform.translation, transform.rotation
        return transform_point(
            xyz, (t.x, t.y, t.z), (q.x, q.y, q.z, q.w),
        )[:2]

    def detection_callback(self, msg):
        """Associate detections with a nearby pose at camera message time."""
        for detection in msg.detections:
            timestamp = stamp_ns(detection.header.stamp) or stamp_ns(msg.header.stamp)
            if not self.valid_stamp(timestamp) or self.map.pose_at(timestamp) is None:
                self.get_logger().warning(
                    'Skipping detection: missing fresh, time-aligned odometry '
                    'or invalid camera timestamp.', throttle_duration_sec=5.0,
                )
                continue
            results = [
                (r.hypothesis.class_id, float(r.hypothesis.score))
                for r in detection.results
            ]
            if self.map.best_class(results) is None:
                continue
            xy = None
            if self.map.mapping_mode == 'spatial':
                try:
                    xy = self.object_position(detection, msg.header, timestamp)
                except (ValueError, self.transform_exception) as error:
                    self.get_logger().warning(
                        f'Skipping unlocalized detection: {error}',
                        throttle_duration_sec=5.0,
                    )
                    continue
            self.map.record(timestamp, results, object_xy=xy)

    def save_map(self):
        """Save sparse JSON and a rectangular CSV without inventing visits."""
        if not self.map.grid:
            self.get_logger().warning('No valid odometry; no map was written.')
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        json_path = self.output_dir / 'field_condition_map.json'
        csv_path = self.output_dir / 'field_condition_map.csv'
        write_atomic(json_path, lambda stream: json.dump(
            self.map.metadata(), stream, indent=4, allow_nan=False,
        ))
        min_col = min(c for c, _ in self.map.grid)
        max_col = max(c for c, _ in self.map.grid)
        min_row = min(r for _, r in self.map.grid)
        max_row = max(r for _, r in self.map.grid)
        # A bad localization jump must not allocate an enormous dense CSV.
        if (max_col - min_col + 1) * (max_row - min_row + 1) > 1_000_000:
            self.get_logger().warning(
                f'Map too large for dense CSV; sparse JSON saved: {json_path}'
            )
            return

        def write_csv(stream):
            writer = csv.writer(stream)
            writer.writerow(['row/y', *range(min_col, max_col + 1)])
            for row in range(max_row, min_row - 1, -1):
                writer.writerow([row, *[
                    self.map.grid.get((col, row), '')
                    for col in range(min_col, max_col + 1)
                ]])

        write_atomic(csv_path, write_csv)
        self.get_logger().info(f'Saved map: {csv_path} and {json_path}')

    def destroy_node(self):
        """Release ROS resources even if map export fails."""
        try:
            self.save_map()
        finally:
            return_value = super().destroy_node()
        return return_value


def main(args=None):
    """Run the mapper and save the map on Ctrl+C or ROS shutdown."""
    rclpy.init(args=args)
    node = None
    try:
        node = FieldGridMapper()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except ExternalShutdownException:
        pass
    finally:
        try:
            if node is not None:
                node.destroy_node()
        finally:
            if rclpy.ok():
                rclpy.shutdown()


if __name__ == '__main__':
    main()
