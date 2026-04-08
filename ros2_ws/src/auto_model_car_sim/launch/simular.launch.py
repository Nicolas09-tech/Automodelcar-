import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, DeclareLaunchArgument, ExecuteProcess
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

def generate_launch_description():
    pkg_name = 'auto_model_car_sim'
    pkg_share = get_package_share_directory(pkg_name)

    # 1. RUTAS DE LOS ARCHIVOS
    
    world_path = os.path.join(pkg_share, 'worlds', 'pista.sdf')
    urdf_path = os.path.join(pkg_share, 'urdf', 'coche.xacro')

    # Convertir Xacro a URDF en crudo
    import xacro
    doc = xacro.process_file(urdf_path)
    robot_desc = doc.toprettyxml(indent='  ')

    # 2. INICIAR GAZEBO HARMONIC
    gazebo_launch_file = os.path.join(get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(gazebo_launch_file),
        launch_arguments={'gz_args': f'-r {world_path}'}.items()
    )

    # 3. PUBLICADOR DEL ESTADO DEL ROBOT (Robot State Publisher)
    # Esto publica la estructura 3D a ROS 2 para que Rviz u otras herramientas la entiendan
    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='both',
        parameters=[{'robot_description': robot_desc}]
    )

    # 4. INYECTAR EL AUTO A GAZEBO (Spawn)
    spawn_entity = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-string', robot_desc,
            '-name', 'automodelcar',
            '-allow_renaming', 'true',
            '-x', '4.0',
            '-y', '6.5',
            '-z', '0.2'
        ],
        output='screen'
    )

    # 5. EL TRADUCTOR (ros_gz_bridge)
    # Traducimos /cmd_vel (Velocidad de ROS a Gazebo)
    # Traducimos /camera/image_raw (Imagen de Gazebo a ROS)
    bridge_node = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            '/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
            '/camera/image_raw@sensor_msgs/msg/Image[gz.msgs.Image'
        ],
        output='screen'
    )

    return LaunchDescription([
        gazebo,
        robot_state_publisher,
        spawn_entity,
        bridge_node
    ])
