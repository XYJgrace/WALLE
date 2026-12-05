"""Regression tests for mapping correctness; no ROS or camera required."""

import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ucsd_robocar_nav2_pkg.field_grid_map import (  # noqa: E402
    FieldGridMap, quaternion_yaw, transform_point,
)


class FieldGridMapTests(unittest.TestCase):
    """Exercise stationary, delayed and spatial detection scenarios."""

    def setUp(self):
        self.grid = FieldGridMap()
        self.t = 10_000_000_000

    def add_pose(self, seconds=0, x=0.2, y=0.2, yaw=0):
        return self.grid.add_pose(
            self.t + round(seconds * 1e9), 'odom', x, y, yaw,
        )

    def test_no_odometry_does_not_create_a_map_or_accept_detections(self):
        self.assertFalse(self.grid.record(self.t, [('0', 0.9)]))
        self.assertEqual(self.grid.grid, {})
        self.assertIsNone(self.grid.metadata()['final_position'])

    def test_stationary_car_stays_in_one_cell_over_time(self):
        for i in range(100):
            self.add_pose(i / 10, x=0.2, y=0.2)
        self.assertEqual(self.grid.grid, {(0, 0): 0})
        self.assertEqual(self.grid.metadata()['final_position'], [0.2, 0.2])

    def test_reverse_and_negative_coordinates_use_measured_positions(self):
        self.add_pose(x=1.2)
        self.add_pose(0.1, x=-0.2)
        self.assertEqual(self.grid.visited, {(1, 0), (-1, 0)})
        # The unsampled intermediate cell was not silently marked visited.
        self.assertNotIn((0, 0), self.grid.grid)

    def test_timestamp_alignment_uses_old_position_not_latest_callback(self):
        self.add_pose(x=0.9)
        self.add_pose(0.2, x=1.1)
        self.grid.record(self.t, [('0', 0.9)])
        self.assertEqual(self.grid.grid, {(0, 0): 1, (1, 0): 0})

    def test_interpolation_uses_shortest_yaw_rotation(self):
        self.add_pose(x=0.5, yaw=math.radians(179))
        self.add_pose(0.2, x=1.5, yaw=math.radians(-179))
        pose = self.grid.pose_at(self.t + 100_000_000)
        self.assertAlmostEqual(pose.x, 1)
        self.assertAlmostEqual(abs(pose.yaw), math.pi)

    def test_stale_odometry_cannot_label_current_detections(self):
        self.add_pose()
        self.assertFalse(self.grid.record(self.t + 1_000_000_000, [('1', 0.9)]))
        self.assertEqual(self.grid.grid, {(0, 0): 0})

    def test_interpolation_does_not_bridge_long_odometry_outage(self):
        self.add_pose()
        self.add_pose(2, x=5)
        self.assertIsNone(self.grid.pose_at(self.t + 1_000_000_000))

    def test_unstamped_out_of_order_and_frame_changed_poses_are_rejected(self):
        self.add_pose()
        for stamp, frame in ((0, 'odom'), (self.t - 1, 'odom'),
                             (self.t, 'odom'), (self.t + 1, 'map'),
                             (self.t + 1, '')):
            with self.subTest(stamp=stamp, frame=frame):
                self.assertFalse(self.grid.add_pose(stamp, frame, 99, 99, 0))
        self.assertEqual(len(self.grid.poses), 1)

    def test_highest_confidence_class_wins_per_box_before_cell_priority(self):
        self.add_pose()
        self.grid.record(self.t, [('upright_cone', 0.95), ('fallen_cone', 0.61)])
        self.assertEqual(self.grid.grid[(0, 0)], 1)

    def test_fallen_cone_priority_is_preserved_across_distinct_objects(self):
        self.add_pose()
        for class_id in ('0', '2', '1', '0'):
            self.grid.record(self.t, [(class_id, 0.9)])
        self.assertEqual(self.grid.grid[(0, 0)], 2)

    def test_invalid_unknown_or_low_confidence_results_are_ignored(self):
        self.add_pose()
        for hypothesis in [('unknown', 1), ('1', 0.59), ('0', math.nan),
                           ('2', math.inf), ('1', 1.1)]:
            self.assertFalse(self.grid.record(self.t, [hypothesis]))
        self.assertEqual(self.grid.grid[(0, 0)], 0)

    def test_2d_map_explicitly_describes_observations_not_object_locations(self):
        self.add_pose()
        self.grid.record(self.t, [('golf_ball', 0.8)])
        metadata = self.grid.metadata()
        self.assertEqual(metadata['mapping_mode'], 'observations')
        self.assertIn('object positions are unknown', metadata['grid_semantics'])

    def test_spatial_mode_never_substitutes_robot_position_for_object(self):
        self.grid = FieldGridMap(mapping_mode='spatial')
        self.add_pose()
        self.assertFalse(self.grid.record(self.t, [('0', 0.9)]))
        self.assertTrue(self.grid.record(self.t, [('0', 0.9)], object_xy=(2.2, 1.2)))
        self.assertEqual(self.grid.grid, {(0, 0): 0, (2, 1): 1})
        self.assertNotIn((2, 1), self.grid.visited)

    def test_metadata_distinguishes_visited_and_unvisited_cells(self):
        self.add_pose(x=4.2, y=-2.2)
        metadata = self.grid.metadata()
        self.assertEqual(metadata['initial_position'], [4.2, -2.2])
        self.assertEqual(metadata['visited_cells'], [[4, -3]])
        self.assertEqual(metadata['frame_id'], 'odom')

    def test_nonfinite_positions_are_rejected(self):
        for x in (math.nan, math.inf, -math.inf):
            self.assertFalse(self.grid.add_pose(self.t, 'odom', x, 0, 0))
        self.assertEqual(self.grid.grid, {})

    def test_invalid_parameters_are_rejected(self):
        for kwargs in ({'cell_size': 0}, {'cell_size': math.nan},
                       {'pose_tolerance': math.inf}, {'pose_tolerance': -1},
                       {'confidence_threshold': 1.1},
                       {'confidence_threshold': math.nan}, {'mapping_mode': 'guess'}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                FieldGridMap(**kwargs)

    def test_pose_history_is_bounded(self):
        for i in range(2100):
            self.add_pose(i / 100)
        self.assertEqual(len(self.grid.poses), 2000)


class GeometryTests(unittest.TestCase):
    """Check complete 3D transforms rather than treating camera z as map z."""

    def test_normalized_odometry_yaw(self):
        yaw = quaternion_yaw(0, 0, 2 * math.sin(0.5), 2 * math.cos(0.5))
        self.assertAlmostEqual(yaw, 1)

    def test_invalid_orientation_is_rejected(self):
        for q in ((0, 0, 0, 0), (0, 0, math.nan, 1)):
            with self.assertRaises(ValueError):
                quaternion_yaw(*q)

    def test_camera_point_rotated_and_translated_into_world(self):
        # A right-angle yaw makes camera x point along world y.
        point = transform_point(
            (2, 0, 0), (10, 20, 0),
            (0, 0, math.sin(math.pi / 4), math.cos(math.pi / 4)),
        )
        self.assertAlmostEqual(point[0], 10)
        self.assertAlmostEqual(point[1], 22)
        self.assertAlmostEqual(point[2], 0)

    def test_camera_optical_depth_can_become_forward_distance(self):
        point = transform_point(
            (0, 0, 3), (0, 0, 0),
            (0, math.sin(math.pi / 4), 0, math.cos(math.pi / 4)),
        )
        self.assertAlmostEqual(point[0], 3)
        self.assertAlmostEqual(point[2], 0)


if __name__ == '__main__':
    unittest.main()
