"""Adapted from SoMo (Unlicense).

Link, joint, actuator and manipulator definitions. A manipulator (one soft finger) is a base link,
``n_act`` actuators and optional tip links; an actuator is ``n_segments`` identical rigid links
joined by revolute joints whose axes cycle through the actuator's joint definitions (two
transverse bending axes, or a single one for a planar actuator).
"""
from __future__ import annotations

from pathlib import Path

import yaml

SHAPES = ("box", "cylinder", "sphere")
JOINT_TYPES = ("revolute", "continuous", "fixed")


def spaced_str(values: list) -> str:
    """``[1, 0.5, 0]`` -> ``"1 0.5 0"`` (the URDF vector format)."""
    return " ".join(str(v) for v in values)


def shape_dimensions(shape_type: str, dimensions: list, height_scale: float = 1.0) -> tuple[list, dict, float]:
    """Scaled dimensions, the URDF geometry attributes and the height (extent along z) of a shape.

    ``height_scale`` scales the extent along the link axis only.
    """
    dims = [float(x) for x in dimensions]
    if shape_type == "box":
        if len(dims) != 3:
            raise ValueError("a box needs 3 dimensions")
        dims = [dims[0], dims[1], dims[2] * height_scale]
        return dims, {"size": spaced_str(dims)}, dims[2]
    if shape_type == "cylinder":
        if len(dims) != 2:
            raise ValueError("a cylinder needs 2 dimensions (length, radius)")
        dims = [dims[0] * height_scale, dims[1]]
        return dims, {"length": str(dims[0]), "radius": str(dims[1])}, dims[0]
    if shape_type == "sphere":
        if len(dims) != 1:
            raise ValueError("a sphere needs 1 dimension (radius)")
        dims = [dims[0] * height_scale]
        return dims, {"radius": str(dims[0])}, 2 * dims[0]
    raise ValueError(f"unsupported shape {shape_type!r}; use one of {SHAPES}")


def inertia_dict(values: list) -> dict:
    """``[ixx, ixy, ixz, iyy, iyz, izz]`` -> URDF ``<inertia>`` attributes."""
    if len(values) != 6:
        raise ValueError("inertial_values needs 6 entries (ixx ixy ixz iyy iyz izz)")
    return dict(zip(("ixx", "ixy", "ixz", "iyy", "iyz", "izz"), (str(v) for v in values)))


class SMLinkDefinition:
    """A rigid link: shape, mass, inertia, colour and an origin offset ``[x, y, z, r, p, y]``."""

    def __init__(self, shape_type: str, dimensions: list, mass: float, inertial_values: list,
                 material_color: list, material_name: str, origin_offset: list | None = None):
        if origin_offset is None:
            origin_offset = [0, 0, 0, 0, 0, 0]
        if len(origin_offset) != 6:
            raise ValueError("origin_offset needs 6 entries [x, y, z, roll, pitch, yaw]")
        self.shape_type = shape_type
        self.dimensions, self.shape_dims, self.height = shape_dimensions(shape_type, dimensions)
        self.mass = mass
        self.inertial_values = inertial_values
        self.inertial_value_dict = inertia_dict(inertial_values)
        self.material_color = material_color
        self.material_name = material_name
        self.origin_offset = origin_offset

    def reduce_height(self, factor: float) -> None:
        """Scale the link's extent along its axis (the half segments at both actuator ends)."""
        self.dimensions, self.shape_dims, self.height = shape_dimensions(
            self.shape_type, self.dimensions, height_scale=factor)


class SMJointDefinition:
    """A joint: type, axis, limits ``[lower, upper, effort, velocity]``, linear spring
    (``spring_stiffness``, ``joint_neutral_position``), a positional offset of the neutral axis
    and the force cap of PyBullet's velocity motor (``joint_control_limit_force``)."""

    def __init__(self, joint_type: str, axis: list | None = None, limits: list | None = None,
                 spring_stiffness: float | None = None, joint_neutral_position: float | None = None,
                 neutral_axis_offset: list | None = None, joint_control_limit_force: float | None = None):
        if joint_type not in JOINT_TYPES:
            raise ValueError(f"unsupported joint type {joint_type!r}; use one of {JOINT_TYPES}")
        if axis is None:
            axis = [1, 0, 0]
        if joint_type == "revolute" and limits is None:
            raise ValueError("revolute joints need limits")
        if neutral_axis_offset is None:
            neutral_axis_offset = [0, 0, 0, 0, 0, 0]
        if len(neutral_axis_offset) != 6 or any(neutral_axis_offset[3:]):
            raise ValueError("neutral_axis_offset must be [x, y, z, 0, 0, 0] (positional only)")
        self.joint_type = joint_type
        self.axis = axis
        self.limits = limits
        self.limits_dict = None if limits is None else dict(
            zip(("lower", "upper", "effort", "velocity"), (str(v) for v in limits)))
        self.spring_stiffness = spring_stiffness
        self.joint_neutral_position = joint_neutral_position
        self.neutral_axis_offset = neutral_axis_offset
        self.joint_control_limit_force = 0.0 if joint_control_limit_force is None else joint_control_limit_force


def _link(d: SMLinkDefinition | dict) -> SMLinkDefinition:
    return d if isinstance(d, SMLinkDefinition) else SMLinkDefinition(**d)


def _joint(d: SMJointDefinition | dict) -> SMJointDefinition:
    return d if isinstance(d, SMJointDefinition) else SMJointDefinition(**d)


class SMActuatorDefinition:
    """``n_segments`` copies of one link; joint ``j`` uses joint definition ``(j - 1) % n_axes``.

    ``planar_flag`` 1: one bending axis; 0: two alternating transverse bending axes.
    """

    def __init__(self, actuator_length: float, n_segments: int, link_definition: SMLinkDefinition | dict,
                 joint_definitions: list, planar_flag: int):
        n_axes = 1 if planar_flag else 2
        if len(joint_definitions) != n_axes:
            raise ValueError(f"planar_flag {planar_flag} needs {n_axes} joint definition(s)")
        self.actuator_length = actuator_length
        self.n_segments = n_segments
        self.link_definition = _link(link_definition)
        self.joint_definitions = [_joint(j) for j in joint_definitions]
        self.planar_flag = planar_flag
        if n_segments * self.link_definition.height != actuator_length:
            raise ValueError("n_segments x link height must equal actuator_length")


class SMManipulatorDefinition:
    """A continuum manipulator: base link, actuators and tip link(s)."""

    def __init__(self, manipulator_name: str, n_act: int, actuator_definitions: list,
                 base_definition: SMLinkDefinition | dict | None = None,
                 tip_definition: SMLinkDefinition | dict | None = None, tip_definitions: list | None = None):
        if len(actuator_definitions) != n_act:
            raise ValueError("number of actuator definitions must equal n_act")
        if tip_definition is not None and tip_definitions is not None:
            raise ValueError("give tip_definition or tip_definitions, not both")
        tips = [tip_definition] if tip_definition is not None else (tip_definitions or [])
        self.manipulator_name = manipulator_name
        self.n_act = n_act
        self.actuator_definitions = [
            a if isinstance(a, SMActuatorDefinition) else SMActuatorDefinition(**a)
            for a in actuator_definitions]
        self.base_definition = None if base_definition is None else _link(base_definition)
        self.tip_definitions = [_link(t) for t in tips]

    @classmethod
    def from_file(cls, path: str | Path) -> SMManipulatorDefinition:
        return cls(**yaml.safe_load(Path(path).read_text()))
