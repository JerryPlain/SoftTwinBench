"""The gripper with objects: the identification assembly, stepped at the control rate, in a world of
free bodies the fingers can touch.

:class:`~softtwinbench.sim.plant.GripperPlant` simulates every finger on its own, which is exact as
long as nothing touches the fingers. To put objects in contact with them, :class:`ScenePlant`
simulates the gripper the way the identification recordings do (``generator.py``): palm and fingers
as one fixed-base multibody (``gripper.load_assembly``), each finger turned to its palm yaw so that
its major axis bends radially, with the same springs, Coulomb joint friction and contact friction.
Spheres and cylinders added with :meth:`ScenePlant.add_sphere` / :meth:`ScenePlant.add_cylinder`
are ordinary rigid bodies; a controller never sees them.

The interface is the plant's: ``reset()``, ``step(u)``, ``fingers``, ``dt``, and the state in the
twin layout ``x_f = [y_major (n), v_major (n), y_minor (n), v_minor (n)]`` of the segment link frames,
expressed in each finger's local frame (major = local y, positive towards the palm centre; minor =
local x). With no objects it follows :class:`GripperPlant` to within the difference between the two
models (the assembly keeps the fingertip as its own link and the centres of mass at the link
frames; see ``plant.py``); ``tests/test_sim_scene.py`` bounds that difference.

Every control step is logged (joint angles and object poses), so a rollout can be rendered
afterwards, frame by frame, from exactly the simulated states.
"""
from __future__ import annotations

import math
import os
import pkgutil
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pybullet as p
import pybullet_data

from .gripper import GRAVITY, GripperSpec, load_assembly, set_joint_friction


def sphere_mesh(radius: float = 1.0, subdivisions: int = 4, bands: tuple = ()) -> Path:
    """An icosphere with smooth normals as an OBJ file (PyBullet's own sphere mesh is coarse).

    ``bands``: keep only the faces whose centre lies in one of these latitude ranges ``(lo, hi)``
    (degrees from the pole), e.g. stripes to lay over a ball. The radius is baked into the vertices,
    one file per radius: with the OpenGL renderer loaded, PyBullet caches a mesh by file name
    together with the scale it was first loaded at."""
    tag = "".join(f"_{lo:g}-{hi:g}" for lo, hi in bands)
    path = Path(tempfile.gettempdir()) / f"softtwinbench_sphere_r{radius:.5f}_{subdivisions}{tag}.obj"
    if path.exists():
        return path
    t = (1 + 5 ** 0.5) / 2
    verts = [np.array(v, float) / np.linalg.norm(v) for v in
             [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
              (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
             (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11),
             (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    for _ in range(subdivisions):
        cache: dict = {}

        def mid(a, b, cache=cache):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = verts[a] + verts[b]
                verts.append(m / np.linalg.norm(m))
                cache[key] = len(verts) - 1
            return cache[key]
        faces = [f for a, b, c in faces for f in
                 ((a, mid(a, b), mid(c, a)), (b, mid(b, c), mid(a, b)), (c, mid(c, a), mid(b, c)),
                  (mid(a, b), mid(b, c), mid(c, a)))]
    if bands:                                   # latitude rings with clean edges instead
        verts, faces, n_lon = [], [], 192
        for lo, hi in bands:
            base = len(verts)
            for lat in np.radians(np.linspace(lo, hi, 4)):
                verts += [np.array([math.sin(lat) * math.cos(lon), math.sin(lat) * math.sin(lon), math.cos(lat)])
                          for lon in np.linspace(0, 2 * math.pi, n_lon, endpoint=False)]
            for row in range(3):
                for j in range(n_lon):
                    a0, a1 = base + row * n_lon + j, base + row * n_lon + (j + 1) % n_lon
                    b0, b1 = a0 + n_lon, a1 + n_lon
                    faces += [(a0, b0, a1), (a1, b0, b1)]
    lines = [f"v {radius * x:.6f} {radius * y:.6f} {radius * z:.6f}" for x, y, z in verts]
    lines += [f"vn {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts]
    lines += [f"f {a + 1}//{a + 1} {b + 1}//{b + 1} {c + 1}//{c + 1}" for a, b, c in faces]
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(path)
    return path


def _connect(sim_dt: float, egl: bool) -> int:
    client = p.connect(p.DIRECT)
    if egl:                                   # the OpenGL renderer must be loaded before any body
        os.environ.setdefault("EGL_PLATFORM", "surfaceless")
        p.loadPlugin(pkgutil.get_loader("eglRenderer").get_filename(), "_eglRendererPlugin",
                     physicsClientId=client)
    p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client)
    p.setGravity(0, 0, GRAVITY, physicsClientId=client)
    p.setTimeStep(sim_dt, physicsClientId=client)
    return client


class ScenePlant:
    """The gripper ``configs/grippers/<gripper>.yaml`` as one multibody with free objects.

    ``egl=True`` loads PyBullet's OpenGL renderer (headless EGL) for rendering the rollout.
    Callbacks: ``on_reset(plant)`` runs once the rest pose is recorded (to place objects);
    ``events[k]`` lists callbacks run before control step ``k``.
    """

    def __init__(self, gripper: GripperSpec | str = "homo", dt: float = 0.02, u_max: float = 6.0,
                 sim_dt: float = 2e-4, egl: bool = False, log_dt: float | None = None):
        self.gripper_name = gripper if isinstance(gripper, str) else gripper.name
        self.gripper = gripper if isinstance(gripper, GripperSpec) else GripperSpec.load(gripper)
        self.fingers = self.gripper.fingers
        self.dt, self.u_max, self.sim_dt = float(dt), float(u_max), float(sim_dt)
        self.n_sub = max(1, round(self.dt / self.sim_dt))
        self.log_dt = self.dt if log_dt is None else float(log_dt)
        self._log_every = max(1, round(self.log_dt / self.sim_dt))
        if self.n_sub % self._log_every:
            raise ValueError("log_dt must divide dt into whole simulation steps")
        self.nx = sum(4 * f.n for f in self.fingers)
        self.nu = 2 * len(self.fingers)
        c = self.client = _connect(self.sim_dt, egl)
        self.plane = p.loadURDF("plane.urdf", physicsClientId=c)
        self.joints = load_assembly(self.gripper, c)
        self.body = self.joints[0].body
        for fj, f in zip(self.joints, self.fingers):
            set_joint_friction(fj, f.friction, c)
        self.joint_ids = [j for fj in self.joints for j in fj.joints]
        self._k = np.array([f.stiffness[a] for fj, f in zip(self.joints, self.fingers) for a in fj.axes])
        self._theta0 = np.array([f.neutral[a] for fj, f in zip(self.joints, self.fingers) for a in fj.axes])
        self._u_index = np.array([2 * i + a for i, fj in enumerate(self.joints) for a in fj.axes])
        self._yaw = np.array([f.yaw for f in self.fingers])
        names = {p.getJointInfo(self.body, j, physicsClientId=c)[12].decode(): j
                 for j in range(p.getNumJoints(self.body, physicsClientId=c))}
        self.tip_links = [names[f"Man{i}_tip0"] for i in range(len(self.fingers))]
        self.objects: dict[str, int] = {}
        self.object_specs: dict[str, tuple[str, dict]] = {}
        self.on_reset: Callable[[ScenePlant], None] | None = None
        self.events: dict[int, list[Callable[[ScenePlant], None]]] = {}
        self.k = 0
        self.log: list[tuple[list[float], dict, list]] = []    # joint angles, object poses, tip points
        self._rest: list[np.ndarray] | None = None

    # ---- simulation ----------------------------------------------------------------------------
    def _substep(self, u: np.ndarray) -> None:
        """``tau_j = -k_a (theta_j - theta0_a) + u_a`` on every joint (``gripper.apply_torques``)."""
        theta = np.array([s[0] for s in p.getJointStates(self.body, self.joint_ids, physicsClientId=self.client)])
        tau = -self._k * (theta - self._theta0) + u.reshape(-1)[self._u_index]
        p.setJointMotorControlArray(self.body, self.joint_ids, p.TORQUE_CONTROL, forces=tau.tolist(),
                                    physicsClientId=self.client)
        p.stepSimulation(physicsClientId=self.client)

    def _backbone(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """World xy positions and velocities of the segment link frames, per finger."""
        pos, vel = [], []
        for fj in self.joints:
            states = p.getLinkStates(fj.body, list(fj.links), computeLinkVelocity=1, physicsClientId=self.client)
            com = np.array([s[0] for s in states])
            x = np.array([s[4] for s in states])
            v = np.array([s[6] for s in states]) + np.cross(np.array([s[7] for s in states]), x - com)
            pos.append(x[:, :2])
            vel.append(v[:, :2])
        return pos, vel

    def _state(self) -> np.ndarray:
        blocks = []
        for yaw, x, v, rest in zip(self._yaw, *self._backbone(), self._rest):
            c, s = math.cos(yaw), math.sin(yaw)
            d = x - rest
            minor_d, major_d = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
            minor_v, major_v = c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1]
            blocks.append(np.concatenate([major_d, major_v, minor_d, minor_v]))
        return np.concatenate(blocks)

    def _record(self) -> None:
        q = [s[0] for s in p.getJointStates(self.body, self.joint_ids, physicsClientId=self.client)]
        poses = {}
        for name, b in self.objects.items():
            pos, orn = p.getBasePositionAndOrientation(b, physicsClientId=self.client)
            poses[name] = (list(pos), list(orn))
        self.log.append((q, poses, self.tip_points().tolist()))

    # ---- plant interface -----------------------------------------------------------------------
    def reset(self, settle_s: float = 3.0) -> np.ndarray:
        """Straighten the fingers, let them settle under zero input, record the rest pose, then
        run ``on_reset``."""
        for j in self.joint_ids:
            p.resetJointState(self.body, j, 0.0, 0.0, physicsClientId=self.client)
        zero = np.zeros((len(self.fingers), 2))
        for _ in range(round(settle_s / self.sim_dt)):
            self._substep(zero)
        self._rest = self._backbone()[0]
        self.k, self.log = 0, []
        if self.on_reset is not None:
            self.on_reset(self)
        self._record()
        return self._state()

    def step(self, u: np.ndarray) -> np.ndarray:
        """Hold ``u`` (n_fingers, 2) = per finger ``(u_major, u_minor)`` for one control period."""
        if self._rest is None:
            raise RuntimeError("call reset() before step()")
        for callback in self.events.get(self.k, []):
            callback(self)
        u = np.clip(np.asarray(u, float).reshape(len(self.fingers), 2), -self.u_max, self.u_max)
        for i in range(1, self.n_sub + 1):
            self._substep(u)
            if i % self._log_every == 0:
                self._record()
        self.k += 1
        return self._state()

    def run_torques(self, u: np.ndarray, log_every: int) -> None:
        """Apply ``u[s]`` (n_fingers, 2) at simulation step ``s``, logging every ``log_every`` steps:
        the dataset generator's loop (``generator.generate``), from the current state."""
        if not self.log:
            self._record()
        for s, us in enumerate(u, start=1):
            self._substep(np.asarray(us, float))
            if s % log_every == 0:
                self._record()

    # ---- scene ---------------------------------------------------------------------------------
    def tip_points(self) -> np.ndarray:
        """World positions ``(n_fingers, 3)`` of the tracked tip points: the last segment link frames,
        whose displacement is the tip of the state ``x``."""
        return np.array([p.getLinkState(fj.body, fj.links[-1], physicsClientId=self.client)[4] for fj in self.joints])

    def local_to_world(self, f: int, d: np.ndarray) -> np.ndarray:
        """Horizontal world offset ``(..., 2)`` of a local ``[major, minor]`` displacement of finger ``f``."""
        c, s = math.cos(self._yaw[f]), math.sin(self._yaw[f])
        d = np.asarray(d, float)
        return np.stack([c * d[..., 1] - s * d[..., 0], s * d[..., 1] + c * d[..., 0]], axis=-1)

    def tip_centres(self) -> np.ndarray:
        """World positions ``(n_fingers, 3)`` of the fingertip sphere centres."""
        out = []
        for j in self.tip_links:
            lo, hi = p.getAABB(self.body, j, physicsClientId=self.client)
            out.append((np.asarray(lo) + np.asarray(hi)) / 2)
        return np.array(out)

    def tip_radius(self) -> float:
        return float(p.getCollisionShapeData(self.body, self.tip_links[0], physicsClientId=self.client)[0][3][0])

    def add_sphere(self, name: str, radius: float, mass: float, position, rgba=(0.9, 0.45, 0.2, 1.0),
                   friction: float = 0.5, rolling_friction: float = 0.0, velocity=None) -> int:
        """A solid sphere. Bullet multiplies the friction coefficients of the two bodies in contact
        (the fingers have 0.5)."""
        c = self.client
        col = p.createCollisionShape(p.GEOM_SPHERE, radius=radius, physicsClientId=c)
        vis = p.createVisualShape(p.GEOM_MESH, fileName=str(sphere_mesh(radius)),
                                  rgbaColor=list(rgba), specularColor=[0.4, 0.4, 0.4], physicsClientId=c)
        body = p.createMultiBody(mass, col, vis, basePosition=list(position), physicsClientId=c)
        self.object_specs[name] = ("sphere", dict(radius=radius, mass=mass, position=list(position), rgba=list(rgba),
                                                  friction=friction, rolling_friction=rolling_friction))
        p.changeDynamics(body, -1, lateralFriction=friction, rollingFriction=rolling_friction,
                         spinningFriction=rolling_friction, physicsClientId=c)
        if velocity is not None:
            p.resetBaseVelocity(body, list(velocity), [0, 0, 0], physicsClientId=c)
        self.objects[name] = body
        return body

    def add_cylinder(self, name: str, radius: float, height: float, position, rgba=(0.35, 0.37, 0.42, 1.0)
                     ) -> int:
        """A fixed (massless) upright cylinder, e.g. a stand."""
        c = self.client
        col = p.createCollisionShape(p.GEOM_CYLINDER, radius=radius, height=height, physicsClientId=c)
        vis = p.createVisualShape(p.GEOM_CYLINDER, radius=radius, length=height, rgbaColor=list(rgba),
                                  physicsClientId=c)
        body = p.createMultiBody(0.0, col, vis, basePosition=list(position), physicsClientId=c)
        self.object_specs[name] = ("cylinder", dict(radius=radius, height=height, position=list(position),
                                                    rgba=list(rgba)))
        self.objects[name] = body
        return body

    def remove(self, name: str) -> None:
        """Take an object out of the scene (moved far below the floor, so logged poses stay valid)."""
        p.resetBasePositionAndOrientation(self.objects[name], [0, 0, -50], [0, 0, 0, 1], physicsClientId=self.client)

    def snapshot(self) -> dict:
        """What :meth:`replay` needs to show the logged rollout in another process."""
        return {"gripper": self.gripper_name, "dt": self.dt, "sim_dt": self.sim_dt, "log_dt": self.log_dt,
                "log": self.log, "objects": self.object_specs}

    @classmethod
    def replay(cls, snap: dict, egl: bool = True) -> ScenePlant:
        """A plant holding a logged rollout, with its objects, ready for :meth:`show`."""
        plant = cls(snap["gripper"], dt=snap["dt"], sim_dt=snap["sim_dt"], egl=egl, log_dt=snap["log_dt"])
        for name, (kind, kw) in snap["objects"].items():
            (plant.add_sphere if kind == "sphere" else plant.add_cylinder)(name, **kw)
        plant.log = snap["log"]
        return plant

    def show(self, k: int) -> None:
        """Put the scene in logged state ``k`` (time ``k * log_dt``), for rendering."""
        q, poses, _ = self.log[k]
        for j, qj in zip(self.joint_ids, q):
            p.resetJointState(self.body, j, qj, 0.0, physicsClientId=self.client)
        for name, body in self.objects.items():
            pos, orn = poses.get(name, ([0, 0, -50], [0, 0, 0, 1]))
            p.resetBasePositionAndOrientation(body, pos, orn, physicsClientId=self.client)

    def close(self) -> None:
        if self.client is not None:
            p.disconnect(self.client)
            self.client = None

    def __enter__(self) -> ScenePlant:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
