"""Physics-informed digital twin of a soft finger: per-axis linear mass-spring-damper chains."""

from .chain import Chain, curvature_operator
from .finger import FingerGeometry, FingerTwin, GripperTwin
from .io import load_finger, load_gripper, save

__all__ = ["Chain", "curvature_operator", "FingerGeometry", "FingerTwin", "GripperTwin",
           "load_finger", "load_gripper", "save"]
