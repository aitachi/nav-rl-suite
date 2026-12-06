import os
from setuptools import find_packages, setup

package_name = 'rl_nav_bridge'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            [os.path.join('resource', package_name)]),
        (os.path.join('share', package_name), ['package.xml']),
        (os.path.join('share', package_name, 'launch'),
            ['launch/rl_planner.launch.py']),
        (os.path.join('share', package_name, 'config'),
            ['config/rl_planner.params.yaml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    entry_points={
        'console_scripts': [
            'rl_planner = rl_nav_bridge.rl_planner_node:main',
        ],
    },
)
