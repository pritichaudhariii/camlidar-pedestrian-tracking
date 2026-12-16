"""All C++ components in one process with intra-process communication, plus recorder/telemetry."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, LoadComposableNodes, Node
from launch_ros.descriptions import ComposableNode
from launch_ros.parameter_descriptions import ParameterValue


def component(plugin, name, parameters=None, condition=None):
    return ComposableNode(
        package="camlidar_ros",
        plugin=f"camlidar_ros::{plugin}",
        name=name,
        parameters=[parameters or {}],
        extra_arguments=[{"use_intra_process_comms": True}],
    )


def number(name, kind):
    return ParameterValue(LaunchConfiguration(name), value_type=kind)


def generate_launch_description():
    arguments = [
        ("model", "/models/pedestrian.onnx"),
        ("with_detector", "true"),
        ("conf", "0.25"),
        ("imgsz", "640"),
        ("box_shrink", "0.8"),
        ("min_points", "3"),
        ("max_age", "5"),
        ("min_hits", "3"),
        ("meas_std", "0.25"),
        ("accel_std", "1.0"),
        ("tracks_out", "/tmp/tracks.jsonl"),
        ("telemetry", "false"),
        ("baseline", "/ws/baselines/baseline.json"),
    ]
    container = ComposableNodeContainer(
        name="camlidar",
        namespace="",
        package="rclcpp_components",
        executable="component_container_mt",
        composable_node_descriptions=[
            component(
                "FusionComponent",
                "fusion",
                {
                    "box_shrink": number("box_shrink", float),
                    "min_points": number("min_points", int),
                },
            ),
            component(
                "TrackerComponent",
                "tracker",
                {
                    "max_age": number("max_age", int),
                    "min_hits": number("min_hits", int),
                    "meas_std": number("meas_std", float),
                    "accel_std": number("accel_std", float),
                },
            ),
        ],
        output="screen",
    )
    detector = LoadComposableNodes(
        target_container="camlidar",
        condition=IfCondition(LaunchConfiguration("with_detector")),
        composable_node_descriptions=[
            component("DecoderComponent", "decoder"),
            component(
                "DetectorComponent",
                "detector",
                {
                    "model": LaunchConfiguration("model"),
                    "conf": number("conf", float),
                    "imgsz": number("imgsz", int),
                },
            ),
        ],
    )
    recorder = Node(
        package="camlidar_ros",
        executable="record_tracks.py",
        parameters=[{"out": LaunchConfiguration("tracks_out")}],
    )
    telemetry = Node(
        package="camlidar_ros",
        executable="telemetry_node.py",
        parameters=[{"baseline": LaunchConfiguration("baseline")}],
        condition=IfCondition(LaunchConfiguration("telemetry")),
        output="screen",
    )
    return LaunchDescription(
        [DeclareLaunchArgument(n, default_value=v) for n, v in arguments]
        + [container, detector, recorder, telemetry]
    )
