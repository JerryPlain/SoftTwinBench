"""Identification dataset generator: excite the simulated gripper and record what it does.

The gripper is one fixed-base multibody (palm and fingers, ``gripper.load_assembly``). Every
simulation step of ``SIM_DT`` sets the joint torques (springs plus the excitation torque of each
finger axis) and advances PyBullet; every ``record_every`` steps the recorder samples the backbone
keypoints, renders the cameras and logs the inputs (see ``recorder.py`` for the dataset layout).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pybullet as p

from .cameras import Camera
from .diagnostics import ActuatorLog
from .excitation import Excitation
from .gripper import (
    SIM_DT,
    GripperSpec,
    apply_torques,
    connect,
    link_frames,
    load_assembly,
    set_joint_friction,
)
from .markers import SurfaceMarkers
from .recorder import Recorder


def generate(gripper: GripperSpec | str, excitation: Excitation, n_steps: int, out_dir: str | Path,
             record_every: int = 10, frames: bool = True, markers: bool = True) -> Path:
    """Simulate ``n_steps`` steps of ``SIM_DT`` and write the dataset to ``out_dir``."""
    if not isinstance(gripper, GripperSpec):
        gripper = GripperSpec.load(gripper)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    u = excitation.torques(n_steps, len(gripper.fingers))
    cameras = [Camera.from_config(c) for c in gripper.cameras]

    client = connect()
    try:
        fingers = load_assembly(gripper, client)
        for fj, finger in zip(fingers, gripper.fingers):
            set_joint_friction(fj, finger.friction, client)
        log = ActuatorLog(fingers, [f.friction for f in gripper.fingers], client)
        surface = None
        if markers:
            surface = SurfaceMarkers(fingers, [f.half_extents for f in gripper.fingers], client)
            surface.create_bodies()
        recorder = Recorder(out_dir, gripper, cameras, client, frames=frames, markers=surface)

        for step in range(n_steps):
            taus = [tau for i, (fj, finger) in enumerate(zip(fingers, gripper.fingers))
                    for tau in apply_torques(fj, finger, u[step, i], client)]
            p.stepSimulation(physicsClientId=client)
            log.accumulate()
            if step % record_every == 0:
                recorder.record(step, u[step], [link_frames(fj, client) for fj in fingers])
                log.snapshot(np.asarray(taus))
    finally:
        p.disconnect(client)

    log.save(out_dir / "actuator_log.npz")
    recorder.save(excitation, n_steps, record_every, log.schema(), SIM_DT)
    return out_dir
