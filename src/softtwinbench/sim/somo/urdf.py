"""Adapted from SoMo (Unlicense).

URDF writers. An actuator of ``n`` segments becomes ``n + 1`` links: a half-height first segment
fixed to the base, ``n - 1`` full segments and a half-height last segment, joined by ``n``
revolute joints named ``..._ax{a}`` after their bending axis ``a``; tip links are fixed to the last
segment.

``create_manipulator_urdf`` writes one manipulator (links ``act{k}Seg{j}``) on its own base link;
inertial frames sit at the segment centres. ``create_cmassembly_urdf`` writes several
manipulators (links ``Man{i}Act{k}Seg{j}``) on a shared base, each placed by an offset
``[x, y, z, roll, pitch, yaw]``; there the inertial frames sit at the link frames (the joints).
"""
from __future__ import annotations

import copy
import xml.etree.ElementTree as ET
from pathlib import Path

from .definitions import SMJointDefinition, SMLinkDefinition, SMManipulatorDefinition, spaced_str


def _origin(values: list) -> dict:
    return {"xyz": spaced_str(values[:3]), "rpy": spaced_str(values[3:])}


def _add_link(robot: ET.Element, name: str, link: SMLinkDefinition, origin: list,
              inertial_origin: bool) -> None:
    node = ET.SubElement(robot, "link", {"name": name})
    for tag in ("visual", "collision"):
        element = ET.SubElement(node, tag)
        ET.SubElement(element, "origin", _origin(origin))
        geometry = ET.SubElement(element, "geometry")
        ET.SubElement(geometry, link.shape_type, link.shape_dims)
        if tag == "visual":
            material = ET.SubElement(element, "material", {"name": link.material_name})
            ET.SubElement(material, "color", {"rgba": spaced_str(link.material_color)})
    inertial = ET.SubElement(node, "inertial")
    ET.SubElement(inertial, "mass", {"value": str(link.mass)})
    ET.SubElement(inertial, "inertia", link.inertial_value_dict)
    if inertial_origin:
        ET.SubElement(inertial, "origin", _origin(origin))


def _add_joint(robot: ET.Element, name: str, parent: str, child: str, joint: SMJointDefinition,
               origin: list) -> None:
    node = ET.SubElement(robot, "joint", {"name": name, "type": joint.joint_type})
    ET.SubElement(node, "parent", {"link": parent})
    ET.SubElement(node, "child", {"link": child})
    ET.SubElement(node, "origin", _origin(origin))
    if joint.axis:
        ET.SubElement(node, "axis", {"xyz": spaced_str(joint.axis)})
    if joint.limits:
        ET.SubElement(node, "limit", joint.limits_dict)


def _add_segment(robot: ET.Element, parent: str, child: str, joint_name: str, link: SMLinkDefinition,
                 joint: SMJointDefinition, previous_link: SMLinkDefinition | None,
                 previous_joint: SMJointDefinition | None, inertial_origin: bool) -> None:
    """Add ``child`` and the joint to ``parent``, stacked on top of ``previous_link``."""
    if previous_link is None:
        segment_origin = [0, 0, 0, 0, 0, 0]
        joint_origin = [0, 0, 0, 0, 0, 0]
    else:
        segment_origin = [0, 0, link.height / 2.0, 0, 0, 0]
        joint_origin = [0, 0, previous_link.height, 0, 0, 0]
    segment_origin = [x - y + u for x, y, u in zip(segment_origin, joint.neutral_axis_offset, link.origin_offset)]
    if previous_joint is None:
        joint_origin = [x + y for x, y in zip(joint_origin, joint.neutral_axis_offset)]
    else:
        joint_origin = [x + y - z for x, y, z in
                        zip(joint_origin, joint.neutral_axis_offset, previous_joint.neutral_axis_offset)]
    _add_link(robot, child, link, segment_origin, inertial_origin)
    _add_joint(robot, joint_name, parent, child, joint, joint_origin)


def _joint_for(actuator, segment: int) -> tuple[SMJointDefinition, str]:
    """Copy of the joint definition below ``segment`` and its name suffix (axes alternate)."""
    axis = 0 if actuator.planar_flag else (segment - 1) % 2
    return copy.copy(actuator.joint_definitions[axis]), f"_ax{axis}"


def _write(robot: ET.Element, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.ElementTree(robot)
    ET.indent(tree)
    robot.tail = "\n"
    tree.write(path, encoding="utf-8", xml_declaration=True)
    return path


def create_manipulator_urdf(manipulator: SMManipulatorDefinition, output_dir: str | Path) -> Path:
    """Write ``<output_dir>/<manipulator_name>.urdf``; returns its path."""
    if manipulator.base_definition is None:
        raise ValueError(f"{manipulator.manipulator_name}: a base_definition is required")
    robot = ET.Element("robot", {"name": manipulator.manipulator_name})
    base = manipulator.base_definition
    _add_link(robot, "base_link", base, [0, 0, base.height / 2, 0, 0, 0], inertial_origin=True)

    child, previous_link, previous_joint, n_added = "base_link", base, None, 0
    for k, actuator in enumerate(manipulator.actuator_definitions):
        for segment in range(actuator.n_segments + 1):
            if n_added == 0:
                joint, suffix = SMJointDefinition(joint_type="fixed"), ""
                previous_joint = joint
            else:
                joint, suffix = _joint_for(actuator, segment)
            parent, child = child, f"act{k}Seg{segment}"
            link = copy.copy(actuator.link_definition)
            if segment == 0:
                link.reduce_height(0.5)
                joint.joint_type = "fixed"
            elif segment == actuator.n_segments:
                link.reduce_height(0.5)
            _add_segment(robot, parent, child, f"{parent}_to_{child}{suffix}", link, joint,
                         previous_link, previous_joint, inertial_origin=True)
            n_added += 1
            previous_joint, previous_link = joint, link

    last = child
    for i, tip in enumerate(manipulator.tip_definitions):
        name = f"tip_link{i}"
        _add_segment(robot, last, name, f"{last}_to_{name}", tip, SMJointDefinition(joint_type="fixed"),
                     previous_link, previous_joint, inertial_origin=True)
    return _write(robot, Path(output_dir) / f"{manipulator.manipulator_name}.urdf")


def create_cmassembly_urdf(base_links: list[SMLinkDefinition],
                           manipulators: list[tuple[SMManipulatorDefinition, list[float]]],
                           assembly_name: str, output_dir: str | Path) -> Path:
    """Write ``<output_dir>/<assembly_name>.urdf``: ``base_links`` fixed to an empty root link and
    every manipulator ``(definition, [x, y, z, roll, pitch, yaw])`` mounted on it; returns its path.

    The first segment of each manipulator is fixed with its link frame at the assembly origin;
    the joint to the second segment carries the offset, so segment 1 sits at ``(x, y, z)`` turned
    by ``(roll, pitch, yaw)``.
    """
    robot = ET.Element("robot", {"name": assembly_name})
    ET.SubElement(robot, "link", {"name": "base_link"})
    for i, link in enumerate(base_links):
        child = f"base_link{i}"
        _add_segment(robot, "base_link", child, f"base_link_to_{child}_fixed", copy.copy(link),
                     SMJointDefinition(joint_type="fixed"), None, None, inertial_origin=False)

    for m, (manipulator, offset) in enumerate(manipulators):
        child, previous_link, previous_joint, n_added = "base_link", None, None, 0
        for k, actuator in enumerate(manipulator.actuator_definitions):
            for segment in range(actuator.n_segments + 1):
                if n_added == 0:
                    joint, suffix = copy.copy(actuator.joint_definitions[0]), ""
                    # previous_joint is the same object: the offset subtracted below cancels in the
                    # first joint's origin and reappears in the second joint's origin.
                    previous_joint = joint
                    previous_link = copy.copy(actuator.link_definition)
                else:
                    joint, suffix = _joint_for(actuator, segment)
                parent, child = child, f"Man{m}Act{k}Seg{segment}"
                link = copy.copy(actuator.link_definition)
                if segment == 0:
                    link.reduce_height(0.5)
                    joint.joint_type = "fixed"
                    joint.neutral_axis_offset = [x - y for x, y in zip(joint.neutral_axis_offset, offset)]
                elif segment == actuator.n_segments:
                    link.reduce_height(0.5)
                _add_segment(robot, parent, child, f"{parent}_to_{child}{suffix}", link, joint,
                             previous_link, previous_joint, inertial_origin=False)
                n_added += 1
                previous_joint, previous_link = joint, link

        last = child
        for i, tip in enumerate(manipulator.tip_definitions):
            name = f"Man{m}_tip{i}"
            _add_segment(robot, last, name, f"{last}_to_{name}", tip, SMJointDefinition(joint_type="fixed"),
                         previous_link, previous_joint, inertial_origin=False)
    return _write(robot, Path(output_dir) / f"{assembly_name}.urdf")
