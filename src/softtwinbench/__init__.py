"""SoftTwinBench: vision-learned digital twins of a soft gripper, and a controller benchmark on them.

``sim``        SoMo / PyBullet three-finger soft gripper: dataset generation and the control plant
``twin``       per-axis linear mass-spring-damper chains, finger and gripper twins
``identify``   twin identification from oracle keypoints or vision (markers, CoTracker)
``control``    controllers (PID, MPC, MPPI, RL), tasks, metrics and the benchmark runner
``viz``        paper-figure style
"""

__version__ = "0.1.0"
