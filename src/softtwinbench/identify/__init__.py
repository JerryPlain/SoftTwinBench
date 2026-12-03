"""Twin identification from oracle keypoints or from vision.

``dataset``     recordings as per-finger local-frame displacements, inputs and design data
``cameras``     rig cameras, back-projection rays, weighted ray triangulation
``markers``     classic vision: colour-marker detection -> triangulation -> backbone
``cotracker``   foundation-model vision: CoTracker3 marker tracks (optional, GPU)
``trust``       SNR of a vision observation against the oracle, per finger and axis
``fit``         axis-dedicated LM fit of the per-axis chains and the stiffness-ratio gate
``pipeline``    supervision channels, per-finger identification, gripper assembly
``evaluate``    rollout, frequency-response and held-out metrics of identified twins
"""

from .dataset import FingerRecord, Recording, load_recording
from .fit import AxisFit, fit_major, fit_minor, ratio_gate, structure_factor
from .pipeline import SUPERVISIONS, gripper_twin, identify_finger, load_config, load_observed

__all__ = ["AxisFit", "FingerRecord", "Recording", "SUPERVISIONS", "fit_major", "fit_minor", "gripper_twin",
           "identify_finger", "load_config", "load_observed", "load_recording", "ratio_gate",
           "structure_factor"]
