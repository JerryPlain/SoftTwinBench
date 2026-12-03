"""Gripper description and the PyBullet building blocks shared by the dataset generator and the plant.

A gripper (``configs/grippers/*.yaml``) is a palm with fingers on a circle of radius ``r``. A finger
(``configs/fingers/*.yaml``) is a SoMo continuum manipulator: ``n`` rigid segments joined by ``n``
revolute joints whose axes alternate between axis 0 (rotation about the local x axis, bending along
local y: the major, soft axis) and axis 1 (rotation about local y, bending along local x: the minor,
stiff axis). Joint ``j`` on axis ``a`` is driven by a linear spring plus the actuator torque of its
axis, applied in Python every simulation step::

    tau_j = -k_a (theta_j - theta0_a) + u_a

while PyBullet's velocity motor (target velocity 0, force cap ``c``) acts as Coulomb joint friction.
A finger at angle ``phi`` on the palm has its base at ``(r cos phi, r sin phi)`` and its local frame
turned by ``yaw = phi + 90 deg`` about z, so that it bends radially along its major axis.
"""
from __future__ import annotations

import math
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pybullet as p
import pybullet_data
import yaml

from .somo import SMLinkDefinition, SMManipulatorDefinition, create_cmassembly_urdf

CONFIGS = Path(__file__).resolve().parents[3] / "configs"
SIM_DT = 1e-3            # PyBullet time step (s)
GRAVITY = -10.0          # along world z (m/s^2)


def config_path(name: str | Path, kind: str) -> Path:
    """A config file given as a path, or as a name under ``configs/<kind>/`` (``.yaml`` optional)."""
    path = Path(name)
    if path.exists():
        return path
    path = CONFIGS / kind / path
    return path if path.suffix == ".yaml" else path.with_name(path.name + ".yaml")


@dataclass
class FingerSpec:
    """One finger of a gripper: its SoMo definition and its place on the palm."""

    config: str                          # config file relative to configs/fingers, e.g. "A_soft.yaml"
    angle_deg: float                     # position on the palm circle, counter-clockwise from +x
    palm_radius: float
    definition: SMManipulatorDefinition

    @classmethod
    def load(cls, name: str, angle_deg: float, palm_radius: float) -> FingerSpec:
        path = config_path(name, "fingers").resolve()
        folder = CONFIGS / "fingers"
        config = path.relative_to(folder).as_posix() if path.is_relative_to(folder) else path.name
        definition = SMManipulatorDefinition.from_file(path)
        actuator = definition.actuator_definitions[0]
        if definition.n_act != 1 or actuator.planar_flag != 0:
            raise ValueError(f"{path}: a finger is one actuator with two bending axes (planar_flag 0)")
        if len({j.joint_control_limit_force for j in actuator.joint_definitions}) != 1:
            raise ValueError(f"{path}: both axes must share joint_control_limit_force")
        return cls(config, float(angle_deg), palm_radius, definition)

    @property
    def actuator(self):
        return self.definition.actuator_definitions[0]

    @property
    def n(self) -> int:
        """Number of segments (= revolute joints = backbone keypoints)."""
        return self.actuator.n_segments

    @property
    def stiffness(self) -> tuple[float, float]:
        """Joint spring stiffness ``(k_0, k_1)`` of axis 0 (major) and axis 1 (minor)."""
        return tuple(j.spring_stiffness for j in self.actuator.joint_definitions)

    @property
    def neutral(self) -> tuple[float, float]:
        """Spring rest angles ``(theta0_0, theta0_1)``."""
        return tuple(j.joint_neutral_position for j in self.actuator.joint_definitions)

    @property
    def friction(self) -> float:
        """Force cap of the velocity motors (Coulomb joint friction)."""
        return self.actuator.joint_definitions[0].joint_control_limit_force

    @property
    def link_mass(self) -> float:
        return self.actuator.link_definition.mass

    @property
    def tip_mass(self) -> float:
        """Mass of the fingertip link(s), fixed to the last segment."""
        return sum(t.mass for t in self.definition.tip_definitions)

    @property
    def half_extents(self) -> list[float]:
        """Half the segment box dimensions (local x, y, z)."""
        return [d / 2.0 for d in self.actuator.link_definition.dimensions]

    @property
    def position(self) -> list[float]:
        """Base of the finger in the palm frame (z = 0)."""
        a = math.radians(self.angle_deg)
        return [self.palm_radius * math.cos(a), self.palm_radius * math.sin(a), 0.0]

    @property
    def yaw(self) -> float:
        """Rotation of the finger's local frame about z (rad)."""
        return math.radians(self.angle_deg) + math.pi / 2


@dataclass
class GripperSpec:
    """A gripper config: palm, fingers and camera rig."""

    name: str
    fingers: list[FingerSpec]
    palm: dict                           # SoMo link definition of the palm
    palm_radius: float
    palm_height: float                   # world z of the palm centre
    cameras: list[dict]

    @classmethod
    def load(cls, gripper: str | Path) -> GripperSpec:
        """Load ``configs/grippers/<gripper>.yaml`` (or a path). ``extends: <gripper>`` takes every
        key not given from that config."""
        cfg = yaml.safe_load(config_path(gripper, "grippers").read_text())
        if "extends" in cfg:
            base = yaml.safe_load(config_path(cfg.pop("extends"), "grippers").read_text())
            cfg = {**base, **cfg}
        fingers = [FingerSpec.load(f["finger"], f["angle_deg"], cfg["palm_radius"]) for f in cfg["fingers"]]
        return cls(cfg["name"], fingers, cfg["palm"], cfg["palm_radius"], cfg["palm_height"], cfg["cameras"])

    def camera(self, name: str) -> dict:
        for cam in self.cameras:
            if cam["name"] == name:
                return cam
        raise KeyError(f"gripper {self.name!r} has no camera {name!r}")


# ---- PyBullet ----------------------------------------------------------------------------------

def connect(dt: float = SIM_DT) -> int:
    """A new headless PyBullet world: gravity along -z, fixed time step ``dt``, a ground plane."""
    client = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client)
    p.setGravity(0, 0, GRAVITY, physicsClientId=client)
    p.setTimeStep(dt, physicsClientId=client)
    p.loadURDF("plane.urdf", physicsClientId=client)
    return client


@dataclass(frozen=True)
class FingerJoints:
    """PyBullet indices of one finger: per segment ``j = 1..n`` the joint below it, that joint's
    bending axis, and the segment's link."""

    body: int
    joints: tuple[int, ...]
    axes: tuple[int, ...]
    links: tuple[int, ...]


def finger_joints(body: int, n: int, prefix: str, client: int) -> FingerJoints:
    """Index map from the SoMo names ``{prefix}{j-1}_to_{prefix}{j}_ax{a}`` (joints) and
    ``{prefix}{j}`` (links), e.g. ``prefix = "Man0Act0Seg"`` in an assembly."""
    joint_index, link_index = {}, {}
    for i in range(p.getNumJoints(body, physicsClientId=client)):
        info = p.getJointInfo(body, i, physicsClientId=client)
        joint_index[info[1].decode()] = i
        link_index[info[12].decode()] = i
    joints, axes = [], []
    for j in range(1, n + 1):
        found = [(joint_index[name], a) for a in (0, 1)
                 if (name := f"{prefix}{j - 1}_to_{prefix}{j}_ax{a}") in joint_index]
        if len(found) != 1:
            raise KeyError(f"body {body}: no unique joint below segment {prefix}{j}")
        joints.append(found[0][0])
        axes.append(found[0][1])
    links = [link_index[f"{prefix}{j}"] for j in range(1, n + 1)]
    return FingerJoints(body, tuple(joints), tuple(axes), tuple(links))


def set_joint_friction(fj: FingerJoints, force: float, client: int) -> None:
    """Velocity motors with target velocity 0 and force cap ``force``: Coulomb joint friction."""
    for jid in fj.joints:
        p.setJointMotorControl2(fj.body, jid, controlMode=p.VELOCITY_CONTROL, force=force,
                                physicsClientId=client)


def apply_torques(fj: FingerJoints, finger: FingerSpec, u, client: int) -> list[float]:
    """Set ``tau_j = -k_a (theta_j - theta0_a) + u_a`` on every joint for the next step.

    ``u = (u_major, u_minor)`` are the actuator torques of axis 0 and 1. Returns ``tau`` per joint.
    """
    k, theta0 = finger.stiffness, finger.neutral
    taus = []
    for jid, a in zip(fj.joints, fj.axes):
        theta = p.getJointState(fj.body, jid, physicsClientId=client)[0]
        tau = -k[a] * (theta - theta0[a]) + float(u[a])
        p.setJointMotorControl2(fj.body, jid, controlMode=p.TORQUE_CONTROL, force=tau, physicsClientId=client)
        taus.append(tau)
    return taus


def link_frames(fj: FingerJoints, client: int) -> list[list[float]]:
    """World positions of the segment link frames (the joints): the backbone keypoints."""
    return [list(p.getLinkState(fj.body, link, physicsClientId=client)[4]) for link in fj.links]


def load_assembly(gripper: GripperSpec, client: int) -> list[FingerJoints]:
    """Build the gripper as one fixed-base multibody (palm + fingers); per-finger index maps."""
    mounts = [(f.definition, [*f.position, 0.0, 0.0, f.yaw]) for f in gripper.fingers]
    with tempfile.TemporaryDirectory() as tmp:
        urdf = create_cmassembly_urdf([SMLinkDefinition(**gripper.palm)], mounts, gripper.name, tmp)
        body = p.loadURDF(str(urdf), basePosition=[0, 0, gripper.palm_height],
                          baseOrientation=[0, 0, 0, 1], useFixedBase=True, physicsClientId=client)
    return [finger_joints(body, f.n, f"Man{i}Act0Seg", client) for i, f in enumerate(gripper.fingers)]
