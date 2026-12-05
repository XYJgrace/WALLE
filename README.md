# WALLE
MAE/ECE 148 Final Project, Team 14

Building an Autonmously Field Inspection Robot. 
Using ROS2 Jazzy Docker Image given in class. Code written and tested by Grace X. 
_________
Locate the following 2 files in ucsd_robocar_nav2_pkg/ucsd_robocar_nav2_pkg/:  
**field_grid_mapper.py** 
- subscribes to measured `nav_msgs/msg/Odometry` on `/odom` and YOLO detections on `/walle/detections`.
- uses measurement timestamps to associate detections with nearby robot poses; saves CSV and JSON on Ctrl+C.
- does not infer forward motion from the IMU or a constant speed.

**oak_yolo_publisher.py** 
- launches the camera with YOLO model  
- make sure to set camera = MOCK when running python manage.py in the first terminal   

Locate and modify the following 2 files:   
**setup.py** and **package.xml**   
Ensure that the converted detection model exists at /home/projects/walle/models/best.rvc2.tar.xz inside Docker.

```
ssh pi@ucsdrobocar-148-#.local
docker start robocar_team#
docker cp ~/.Xauthority robocar_team14:/tmp/.Xauthority
docker exec -it \
  -e DISPLAY=$DISPLAY \
  -e XAUTHORITY=/tmp/.Xauthority \
  robocar_team# bash
source_ros2
build_ros2
```

## Terminal 1
### Directions for running
```
cd ~/mycar
nano ~/mycar/myconfig.py
```
Inside config, ensure the following: 
```
CAMERA_TYPE = "MOCK"
USE_JOYSTICK_AS_DEFAULT = True 
AUTO_RECORD_ON_THROTTLE = False
```
save the config file, then drive the car (can be replaced with autonomous navigation)
```
python3 manage.py drive
```
This terminal will allow the user to manually drive the car through the intended inspection field. It will not launch the camera. The camera will be launched in the second terminal. 

## Terminal 2
### Directions for running
```
source_ros2
build_ros2
ros2 run ucsd_robocar_nav2_pkg oak_yolo_publisher
ros2 topic echo /oak/imu/data --once
ros2 topic echo /walle/detections --once
```
This terminal launches the oak_yolo_publisher.py and publishes the IMU and detection data from the Oak D Lite camera. 

## Terminal 3 — Field mapper (hardware validation required)
First start a measured odometry source and verify its topic:

```
ros2 topic echo /odom --once
```

It must publish `nav_msgs/msg/Odometry` with a nonempty fixed `header.frame_id`,
a valid orientation, and measurement timestamps using the same ROS clock as the camera.
DonkeyCar `manage.py drive` and the camera publisher alone do **not** provide this topic.
The VESC ROS stack has a `vesc_to_odom_node` (see `ucsd_robocar_actuator2_pkg/launch/vesc_odom.launch.py`);
configure and verify the appropriate source for your hardware before running the mapper.
If odometry is absent or stale, detections are skipped instead of inventing movement.

### Directions for running
```
cd /home/projects/ros2_ws
build_ros2 
source_ros2 

ros2 run ucsd_robocar_nav2_pkg field_grid_mapper \
  --ros-args \
  -p odom_topic:=/odom \
  -p detection_topic:=/walle/detections \
  -p mapping_mode:=observations \
  -p cell_size:=1.0 \
  -p confidence_threshold:=0.60
```
`observations` is compatible with the current `oak_yolo_publisher.py` and its
`vision_msgs/msg/Detection2DArray` output. **A cell describes where the robot saw
an object; it does not locate the object itself.** 2D boxes alone contain no
metric distance. The JSON explicitly records these semantics.
The current camera publisher timestamps messages at host publication time,
not hardware capture time; camera/USB processing latency therefore remains
part of the observation-position error. A capture-stamped publisher is needed
for more accurate alignment while moving.

For actual object locations, a separate depth/spatial detector must publish
`vision_msgs/msg/Detection3DArray` with measured box centers in meters, stamped
at capture time. The current publisher does not provide this output. Run:

```
ros2 run ucsd_robocar_nav2_pkg field_grid_mapper --ros-args \
  -p odom_topic:=/odom \
  -p mapping_mode:=spatial \
  -p detection_topic:=/walle/spatial_detections
```

Spatial detections must already use the odometry frame, or have a complete TF
chain from the detection frame into that frame at capture time. This includes
the camera extrinsic calibration and moving robot pose; the VESC configuration
currently sets `publish_tf: false`. Missing transforms cause a detection to be
skipped, never placed at the robot's position.

In both modes, `pose_tolerance` (default 0.25 seconds) bounds detection/odometry
alignment; `max_message_age` (default 1.0 second) rejects stale messages. Nearby
bracketing poses are interpolated; a single nearby pose may be used within the
tolerance. Stop/reverse motion comes from measured odometry. Frame changes and
out-of-order odometry are rejected; restart the mapper after resetting odometry
or looping a bag. Class IDs must match the model: 0 upright cone, 1 fallen cone,
2 golf ball, as in the camera publisher. For multiple hypotheses for one box,
only the most confident recognized class above threshold is used. Within a
cell, fallen cone takes priority over golf ball, then upright cone.

Output is saved under `~/walle_output/` (override with `-p output_dir:=/path`):

- `field_condition_map.csv`: rows descend in y; column labels are x indices.
  Zero means a visited cell with no accepted detection; blank means unvisited
  with no accepted detection. Only sampled robot cells count as visited.
- `field_condition_map.json`: sparse grid, visited cells, actual initial/final
  odometry position, fixed frame and mapping mode. In spatial mode, a cell may
  contain a detected object without having been visited by the robot.

Nothing is written without valid odometry. Each output file is replaced
atomically. A rectangular export exceeding one million cells is omitted while
the sparse JSON is retained. The two files are not a transactional pair: check
the terminal for export errors before using an existing CSV after a failed run.

Hardware-free regression checks:

```
python3 -m unittest discover -s ucsd_robocar_nav2_pkg/test -p 'test_field_grid*.py'
```

The following section describes the overall project goals; route following,
obstacle-triggered stopping and return-to-start are not implemented by the mapper.
_________
## Package will accomplish the following: 
AI based detection on OAK-D camera: train model to identify upright cones, fallen cones, golf ball
Condition mapping: start with empty map; associate detections with GPS locations and update a spatial grid with numbers corresponding to object & condition
if cone obstructs planned path, record condition and return to starting point as route cannot be safely completed. 
At the end of trip, returns grid map with values correctly describing the condition of the field

### To do so, package will:
process image data from OAD-D Lite camera and when object of interest is detected, return a specific number. e.g.
- Upright cone: return 1
- Fallen cone: return 2
- Golf ball: return 3
Robocar starts at the corner of a square field and divide the field into grids. Initialize all grid cell value at 0. Within each grid cell that the robocar visits, it will save a number for that grid cell depending on what the camera detected. 
Robocar makes it way through all grid cells through a predetermined path. At the last grid cell, it will return a "condition map" in which all grid cells have updated values.
_________

#### Example of a 2x2 grid with the field divided into 4:

##### Initial condition map:

|_0_|_0_|   
|_0_|_0_|  


##### Final condition map:

|_1_|_2_|   
|_3_|_1_|


Where upright cone is detected in 2 places, 1 fallen cone is detected in top right, and a golf ball detected in bottom left.   

## Troubleshooting
#### Topic doesn't exist / doesn't detect condition:
After launching the oak_yolo_publisher, check that the following ros topics exist:
```
/oak/imu/data
/walle/detections
```
With the code:
```
ros2 topic list -t
ros2 topic echo /oak/imu/data --once
ros2 topic echo /walle/detections --once
```
#### Robot doesn't move:
Double check controller is connected with 
```
bluetoothctl
```
and ensure that the config file is modified. 
#### Cannot open camera / camera doesn't exist:
- ensure that DonkeyCar config has camera set as MOCK. Only one terminal (oak_yolo_publisher) should open and operate the camera
- ensure that the camera is connected by a blue usb to the blue usb port on rpi. This ensures that the large amounts of data can be processed by rpi.
- 

## References: 
- Package used in completing ROS laps (PID control + camera to ensure car stays to the right of center yellow line on track): docker pull ghcr.io/ucsd-silberman-classes-and-projects/ucsd_robocar:stable
- YOLO AI Detection model trained on RoboFlow
- ChatGPT used in code generation


