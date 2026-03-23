from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(
            package='planning',
            executable='planning_node',
            name='planning_node',
            output='screen',
            remappings=[
                # Uncomment and modify if you need to remap topics
                # ('sensors/camera', '/your_camera/image_raw'),
                # ('vehicle_control_cmd/teleops', '/your_rc/control'),
            ]
        ),
    ])