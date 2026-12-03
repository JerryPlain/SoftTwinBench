"""SoMo / PyBullet simulation of the three-finger soft gripper.

``gripper``      gripper / finger configs and the PyBullet building blocks (springs, friction, joints)
``excitation``   actuator torque signals for identification recordings
``generator``    dataset generator (``generate``), with ``cameras``, ``markers``, ``diagnostics`` and
                 ``recorder`` for what it records
``plant``        ``GripperPlant``, the control plant at the control rate
``somo``         the trimmed SoMo subset that writes the URDFs
"""

from .excitation import Excitation
from .generator import generate
from .gripper import FingerSpec, GripperSpec
from .plant import GripperPlant

__all__ = ["Excitation", "FingerSpec", "GripperPlant", "GripperSpec", "generate"]
