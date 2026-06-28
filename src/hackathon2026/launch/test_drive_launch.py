from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(package='hackathon2026', executable='drive_node', name='drive_node', output='screen')
    ])
