"""Exercise mapper callbacks and files using explicit ROS interface doubles."""

import csv
import importlib.util
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class FakeNode:
    """Minimal Node interface; these tests do not claim to run ROS middleware."""

    overrides = {}

    def __init__(self, name):
        self.params = {}
        self.logger = Mock()
        self.clock = NS(now=lambda: NS(nanoseconds=10_000_000_000))
        self.subscriptions = []
        self.destroyed = False

    def declare_parameter(self, name, default):
        self.params[name] = self.overrides.get(name, default)

    def get_parameter(self, name):
        return NS(value=self.params[name])

    def get_logger(self):
        return self.logger

    def get_clock(self):
        return self.clock

    def create_subscription(self, msg_type, topic, callback, qos):
        self.subscriptions.append((msg_type, topic, callback, qos))
        return self.subscriptions[-1]

    def destroy_node(self):
        self.destroyed = True
        return True


def load_mapper_with_ros_doubles():
    """Load an isolated copy so real ROS tests are not affected by stubs."""
    modules = {}
    exports = {
        'rclpy': {},
        'rclpy.node': {'Node': FakeNode},
        'rclpy.executors': {'ExternalShutdownException': type('Shutdown', (Exception,), {})},
        'rclpy.qos': {'qos_profile_sensor_data': object()},
        'rclpy.time': {'Time': lambda **kwargs: NS(**kwargs)},
        'nav_msgs': {},
        'nav_msgs.msg': {'Odometry': type('Odometry', (), {})},
        'vision_msgs': {},
        'vision_msgs.msg': {
            'Detection2DArray': type('Detection2DArray', (), {}),
            'Detection3DArray': type('Detection3DArray', (), {}),
        },
        'tf2_ros': {
            'Buffer': Mock,
            'TransformListener': lambda *args: Mock(),
            'TransformException': type('TransformException', (Exception,), {}),
        },
    }
    for name, attrs in exports.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        modules[name] = module
    path = Path(__file__).resolve().parents[1] / 'ucsd_robocar_nav2_pkg/field_grid_mapper.py'
    spec = importlib.util.spec_from_file_location(
        'ucsd_robocar_nav2_pkg._mapper_test_copy', path,
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module, modules


def header(seconds=10, frame='odom'):
    """Build a message header in the test's ROS clock domain."""
    ns = round(seconds * 1e9)
    return NS(stamp=NS(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000),
              frame_id=frame)


def odometry(seconds=10, x=0.2, y=0.2):
    """Build an odometry message with a valid identity quaternion."""
    return NS(header=header(seconds), pose=NS(pose=NS(
        position=NS(x=x, y=y, z=0), orientation=NS(x=0, y=0, z=0, w=1),
    )))


def detections(seconds=10, frame='oak_rgb_camera'):
    """Build a recognized detection with a bounding box center."""
    detection = NS(
        header=header(seconds, frame),
        results=[NS(hypothesis=NS(class_id='0', score=0.9))],
        bbox=NS(center=NS(position=NS(x=2.2, y=1.2, z=0.5))),
    )
    return NS(header=header(seconds, frame), detections=[detection])


class MapperAdapterTests(unittest.TestCase):
    """Verify message validation, spatial transforms and durable output."""

    def setUp(self):
        self.module, self.modules = load_mapper_with_ros_doubles()
        FakeNode.overrides = {}
        self.node = self.module.FieldGridMapper()

    def tearDown(self):
        FakeNode.overrides = {}

    def spatial_node(self):
        FakeNode.overrides = {
            'mapping_mode': 'spatial', 'detection_topic': '/walle/spatial_detections',
        }
        # Spatial dependencies are deliberately lazy imports.
        with patch.dict(sys.modules, self.modules):
            return self.module.FieldGridMapper()

    def test_default_subscriptions_expect_odometry_and_2d_detections(self):
        types_topics = [(kind.__name__, topic) for kind, topic, _, _ in self.node.subscriptions]
        self.assertEqual(types_topics, [
            ('Odometry', '/odom'), ('Detection2DArray', '/walle/detections'),
        ])

    def test_invalid_message_times_are_rejected(self):
        for seconds in (0, 8, 11):
            self.node.odom_callback(odometry(seconds))
        self.assertEqual(self.node.map.grid, {})

    def test_invalid_quaternion_does_not_update_position(self):
        msg = odometry()
        msg.pose.pose.orientation.w = 0
        self.node.odom_callback(msg)
        self.assertEqual(self.node.map.grid, {})

    def test_stationary_odometry_and_delayed_detection_use_measurement_time(self):
        self.node.odom_callback(odometry(9.8, x=0.9))
        self.node.odom_callback(odometry(10, x=1.1))
        self.node.detection_callback(detections(9.8))
        self.assertEqual(self.node.map.grid, {(0, 0): 1, (1, 0): 0})

    def test_missing_or_stale_odometry_skips_detections(self):
        self.node.detection_callback(detections())
        self.assertEqual(self.node.map.grid, {})
        self.node.odom_callback(odometry(9.5))
        self.node.detection_callback(detections())
        self.assertEqual(self.node.map.grid, {(0, 0): 0})

    def test_zero_detection_stamp_can_use_array_capture_time(self):
        self.node.odom_callback(odometry())
        msg = detections()
        msg.detections[0].header = header(0, '')
        self.node.detection_callback(msg)
        self.assertEqual(self.node.map.grid[(0, 0)], 1)

    def test_spatial_transform_is_looked_up_at_capture_time(self):
        node = self.spatial_node()
        node.odom_callback(odometry())
        node.tf_buffer.lookup_transform.return_value = NS(transform=NS(
            translation=NS(x=10, y=20, z=0),
            rotation=NS(x=0, y=0, z=math.sin(math.pi / 4), w=math.cos(math.pi / 4)),
        ))
        node.detection_callback(detections())
        self.assertEqual(node.map.grid[(8, 22)], 1)
        args = node.tf_buffer.lookup_transform.call_args.args
        self.assertEqual(args[:2], ('odom', 'oak_rgb_camera'))
        self.assertEqual(args[2].nanoseconds, 10_000_000_000)
        self.assertEqual(node.map.grid[(0, 0)], 0)

    def test_spatial_detection_already_in_world_frame_needs_no_tf(self):
        node = self.spatial_node()
        node.odom_callback(odometry())
        node.detection_callback(detections(frame='odom'))
        node.tf_buffer.lookup_transform.assert_not_called()
        self.assertEqual(node.map.grid[(2, 1)], 1)

    def test_missing_tf_does_not_put_object_in_robot_cell(self):
        node = self.spatial_node()
        node.odom_callback(odometry())
        node.tf_buffer.lookup_transform.side_effect = node.transform_exception('no TF')
        node.detection_callback(detections())
        self.assertEqual(node.map.grid, {(0, 0): 0})

    def test_csv_blanks_differ_from_visited_zero_and_json_has_metadata(self):
        self.node.odom_callback(odometry(9.8, x=0.2))
        self.node.odom_callback(odometry(10, x=2.2))
        self.node.detection_callback(detections())
        with TemporaryDirectory() as directory:
            self.node.output_dir = Path(directory)
            self.node.save_map()
            with open(Path(directory) / 'field_condition_map.csv', newline='') as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(rows, [['row/y', '0', '1', '2'], ['0', '0', '', '1']])
            data = json.loads((Path(directory) / 'field_condition_map.json').read_text())
            self.assertEqual(data['visited_cells'], [[0, 0], [2, 0]])
            self.assertEqual(data['mapping_mode'], 'observations')
            self.assertFalse(list(Path(directory).glob('.*')))

    def test_no_odometry_leaves_existing_outputs_untouched(self):
        with TemporaryDirectory() as directory:
            self.node.output_dir = Path(directory)
            old_file = Path(directory) / 'field_condition_map.json'
            old_file.write_text('previous run')
            self.node.save_map()
            self.assertEqual(old_file.read_text(), 'previous run')

    def test_atomic_write_failure_preserves_previous_file(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'map.json'
            path.write_text('previous run')

            def failing_writer(stream):
                stream.write('partial')
                raise OSError('disk full')

            with self.assertRaises(OSError):
                self.module.write_atomic(path, failing_writer)
            self.assertEqual(path.read_text(), 'previous run')
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_export_failure_still_releases_node(self):
        with patch.object(self.node, 'save_map', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                self.node.destroy_node()
        self.assertTrue(self.node.destroyed)


if __name__ == '__main__':
    unittest.main()
