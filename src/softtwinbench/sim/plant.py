"""Control plant: the simulated soft gripper, stepped at the control rate.

Every finger is its own fixed-base SoMo manipulator standing at its place on the palm. The fingers
never touch and gravity acts along their backbones, so they are dynamically independent and are not
turned to their palm yaw: every finger's local frame is the world frame. The joints carry the
springs and the Coulomb friction of ``gripper.py``. A control step holds the actuator
torques ``u[f] = (u_major, u_minor)``, clipped to ``|u| <= u_max``, for ``dt / sim_dt`` simulation
steps of ``sim_dt``.

Integration step. The springs are applied explicitly, once per simulation step, so a light finger
driven by fast-switching torques can go numerically unstable at the generator's ``SIM_DT`` = 1 ms
(the light 12-segment finger of the heterogeneous gripper explodes within a few control steps
under a chattering policy). ``sim_dt`` = 0.2 ms is stable there; on smooth inputs it reproduces the
1 ms dynamics within a few percent of the tip range, well below the twins' own model error. The
benchmark sets it in ``configs/benchmark.yaml`` (``plant.sim_dt``).

The measured state stacks the fingers in the twin layout,
``x_f = [y_major (n), v_major (n), y_minor (n), v_minor (n)]``: displacements of the ``n`` backbone
points from the rest pose recorded by ``reset()`` and their velocities, along the finger's local y
(major) and x (minor) axes. The tip of finger ``f`` is ``(x_f[n - 1], x_f[3n - 1])``.

Measured points. By default (``points="frame"``) these are the segment link frames, i.e. the joints:
the very points the generator writes to ``keypoints.npy`` (``gripper.link_frames``, PyBullet's
``worldLinkFramePosition``), on which the twins are identified. In the generator's assembly the
link inertial frames coincide with the link frames, so there they are also the centres of mass.
The plant's per-finger URDFs place each centre of mass at the segment centre instead, and merge the
fingertip into the last segment; ``points="com"`` measures those centres of mass, as the original
benchmark plant did (bitwise identical to it; its tip moves further than the last joint).
"""
from __future__ import annotations

import tempfile

import numpy as np
import pybullet as p

from .cameras import Camera
from .gripper import (
    SIM_DT,
    FingerSpec,
    GripperSpec,
    apply_torques,
    connect,
    finger_joints,
    set_joint_friction,
)
from .somo import create_manipulator_urdf

POINTS = ("frame", "com")


class GripperPlant:
    """The gripper ``configs/grippers/<gripper>.yaml`` as a plant with control period ``dt`` (s),
    torque bound ``u_max``, measured ``points`` ("frame" or "com") and simulation step ``sim_dt``
    (s; default the generator's). Call ``reset()`` first."""

    def __init__(self, gripper: GripperSpec | str = "homo", dt: float = 0.02, u_max: float = 6.0,
                 points: str = "frame", sim_dt: float = SIM_DT):
        if points not in POINTS:
            raise ValueError(f"points must be one of {POINTS}")
        self.gripper = gripper if isinstance(gripper, GripperSpec) else GripperSpec.load(gripper)
        self.fingers: list[FingerSpec] = self.gripper.fingers
        self.dt, self.u_max, self.points, self.sim_dt = float(dt), float(u_max), points, float(sim_dt)
        self.n_sub = max(1, round(self.dt / self.sim_dt))
        self.nx = sum(4 * f.n for f in self.fingers)
        self.nu = 2 * len(self.fingers)
        self._client = connect(self.sim_dt)
        self._joints = []
        with tempfile.TemporaryDirectory() as tmp:
            for f in self.fingers:
                body = p.loadURDF(str(create_manipulator_urdf(f.definition, tmp)),
                                  [f.position[0], f.position[1], self.gripper.palm_height],
                                  [0, 0, 0, 1], useFixedBase=1,
                                  flags=p.URDF_MAINTAIN_LINK_ORDER | p.URDF_MERGE_FIXED_LINKS,
                                  physicsClientId=self._client)
                fj = finger_joints(body, f.n, "act0Seg", self._client)
                set_joint_friction(fj, f.friction, self._client)
                self._joints.append(fj)
        self._rest: list[np.ndarray] | None = None

    # ---- simulation ----------------------------------------------------------------------------
    def _substep(self, u: np.ndarray) -> None:
        for fj, finger, uf in zip(self._joints, self.fingers, u):
            apply_torques(fj, finger, uf, self._client)
        p.stepSimulation(physicsClientId=self._client)

    def _backbone(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """World xy positions and velocities ``(n, 2)`` of the measured backbone points per finger."""
        pos, vel = [], []
        for fj in self._joints:
            states = [p.getLinkState(fj.body, link, computeLinkVelocity=1, physicsClientId=self._client)
                      for link in fj.links]
            com = np.array([s[0] for s in states])
            v_com = np.array([s[6] for s in states])
            if self.points == "com":
                x, v = com, v_com
            else:                                       # velocity of the link frame origin
                x = np.array([s[4] for s in states])
                v = v_com + np.cross(np.array([s[7] for s in states]), x - com)
            pos.append(x[:, :2])
            vel.append(v[:, :2])
        return pos, vel

    def _state(self) -> np.ndarray:
        pos, vel = self._backbone()
        blocks = []
        for x, v, rest in zip(pos, vel, self._rest):
            d = x - rest                                # local = world axes: x minor, y major
            blocks.append(np.concatenate([d[:, 1], v[:, 1], d[:, 0], v[:, 0]]))
        return np.concatenate(blocks)

    # ---- plant interface -----------------------------------------------------------------------
    def reset(self, vel_tol: float = 2e-3, max_s: float = 8.0) -> np.ndarray:
        """Straighten every joint, let the fingers settle under zero input, record the rest pose.

        Straightening first matters: with Coulomb friction a finger relaxing from a deflected
        pose stops wherever friction catches it.
        """
        for fj in self._joints:
            for jid in fj.joints:
                p.resetJointState(fj.body, jid, targetValue=0.0, targetVelocity=0.0, physicsClientId=self._client)
        zero = np.zeros((len(self.fingers), 2))
        check = max(1, round(0.05 / self.sim_dt))                     # test for rest every 50 ms
        for step in range(1, round(max_s / self.sim_dt) + 1):
            self._substep(zero)
            if step % check == 0 and max(np.linalg.norm(v, axis=1).max() for v in self._backbone()[1]) < vel_tol:
                break
        self._rest = self._backbone()[0]
        return self._state()

    def step(self, u: np.ndarray) -> np.ndarray:
        """Hold ``u`` (n_fingers, 2) = per finger ``(u_major, u_minor)`` for one control period."""
        if self._rest is None:
            raise RuntimeError("call reset() before step()")
        u = np.clip(np.asarray(u, float).reshape(len(self.fingers), 2), -self.u_max, self.u_max)
        for _ in range(self.n_sub):
            self._substep(u)
        return self._state()

    def joint_angles(self) -> list[np.ndarray]:
        """Per finger, the angle of the joint below every segment ``(n,)`` (rad), base first."""
        return [np.array([s[0] for s in p.getJointStates(fj.body, list(fj.joints), physicsClientId=self._client)])
                for fj in self._joints]

    def render(self, width: int = 640, height: int = 480, camera: str | dict = "cam0") -> np.ndarray:
        """RGB frame ``(height, width, 3)`` uint8 from a camera of the gripper rig (by name) or a
        camera config (PyBullet yaw / pitch / distance / target, optional fov), software-rendered."""
        cfg = self.gripper.camera(camera) if isinstance(camera, str) else camera
        return Camera.from_config({**cfg, "width": width, "height": height}).capture(self._client)[0]

    def close(self) -> None:
        if self._client is not None:
            p.disconnect(self._client)
            self._client = None

    def __enter__(self) -> GripperPlant:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
