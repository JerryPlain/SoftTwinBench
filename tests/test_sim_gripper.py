import math
import xml.etree.ElementTree as ET

import numpy as np
import pybullet as p
import pytest

from softtwinbench.sim.gripper import (
    GripperSpec,
    apply_torques,
    connect,
    link_frames,
    load_assembly,
    set_joint_friction,
)
from softtwinbench.sim.somo import SMLinkDefinition, create_manipulator_urdf


@pytest.fixture
def client():
    c = connect()
    yield c
    p.disconnect(c)


def test_gripper_specs():
    homo, hetero = GripperSpec.load("homo"), GripperSpec.load("hetero")
    assert [f.n for f in homo.fingers] == [10, 10, 10]
    assert [f.n for f in hetero.fingers] == [6, 12, 8]
    assert [f.config for f in hetero.fingers] == ["A_soft.yaml", "E_mixed.yaml", "D_heavy.yaml"]
    b = homo.fingers[0]
    assert b.stiffness == (87.4286, 414.857) and b.friction == 0.4 and b.tip_mass == 0.015
    assert [c["name"] for c in GripperSpec.load("hetero_closeup").cameras][-2:] == ["cam1_minor", "cam1_minor_b"]
    probe = GripperSpec.load("probes/n6")                     # extends homo, replaces the fingers
    assert probe.name == "probe_n6" and probe.cameras == homo.cameras
    assert [f.n for f in probe.fingers] == [6, 6, 6] and probe.fingers[0].friction == 0.1


def test_finger_placement():
    f1 = GripperSpec.load("homo").fingers[1]
    np.testing.assert_allclose(f1.position, [0.7 * math.cos(math.radians(120)), 0.7 * math.sin(math.radians(120)), 0])
    assert math.degrees(f1.yaw) == pytest.approx(210.0)


def test_link_reduce_height():
    link = SMLinkDefinition("box", [0.4, 0.3, 0.2], 1.0, [1, 0, 0, 1, 0, 1], [1, 1, 1, 1], "white")
    link.reduce_height(0.5)
    assert link.dimensions == [0.4, 0.3, 0.1] and link.height == 0.1 and link.shape_dims == {"size": "0.4 0.3 0.1"}


def test_manipulator_urdf_alternates_axes(tmp_path):
    finger = GripperSpec.load("hetero").fingers[0]
    root = ET.parse(create_manipulator_urdf(finger.definition, tmp_path)).getroot()
    revolute = [j.get("name") for j in root.iter("joint") if j.get("type") == "revolute"]
    assert len(revolute) == finger.n
    assert [name[-3:] for name in revolute] == ["ax0", "ax1"] * (finger.n // 2)


def test_assembly_joint_maps(client):
    gripper = GripperSpec.load("hetero")
    fingers = load_assembly(gripper, client)
    assert len({fj.body for fj in fingers}) == 1
    for fj, spec in zip(fingers, gripper.fingers):
        assert len(fj.joints) == len(fj.links) == spec.n
        assert fj.axes == tuple(j % 2 for j in range(spec.n))
        assert fj.joints == fj.links                       # in PyBullet a link shares its parent joint's index
    for fj, spec in zip(fingers, gripper.fingers):        # first joint: 1.5 segments above the palm centre
        x, y, z = link_frames(fj, client)[0]
        height = spec.actuator.link_definition.height
        assert (x, y, z) == pytest.approx([*spec.position[:2], 0.2 + 1.5 * height], abs=1e-6)   # float32


def test_springs_and_friction_settle_a_bent_finger(client):
    gripper = GripperSpec.load("homo")
    fingers = load_assembly(gripper, client)
    fj, spec = fingers[0], gripper.fingers[0]
    for f in fingers:
        set_joint_friction(f, spec.friction, client)
    taus = apply_torques(fj, spec, (1.0, -0.5), client)
    assert taus == [1.0 if a == 0 else -0.5 for a in fj.axes]     # straight finger: no spring torque yet
    for _ in range(300):
        for f in fingers:
            apply_torques(f, spec, (1.0, -0.5), client)
        p.stepSimulation(physicsClientId=client)
    theta = np.array([p.getJointState(fj.body, j, physicsClientId=client)[0] for j in fj.joints])
    k = np.array([spec.stiffness[a] for a in fj.axes])
    u = np.array([1.0 if a == 0 else -0.5 for a in fj.axes])
    # static balance k theta = u up to friction (cap 0.4) and gravity on the bent finger
    assert np.abs(k * theta - u).max() < 0.5
    assert np.all(np.sign(theta) == np.sign(u))
