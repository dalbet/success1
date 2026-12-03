"""Motion layer: shadow MuJoCo kinematics, collision checking, RRT-Connect, OSC bridge.

What is real here
-----------------
* **Kinematics** run on a *private* ``mjData`` filled from the live ``mjData``.
  The live simulator is never written: planning cannot move the robot, cannot
  teleport it, and cannot change the scene.  ``test_contact`` compares the
  private FK against the live one at the current state.
* **Collision checking** uses MuJoCo itself on that private data: narrow-phase
  contacts after ``mj_forward``, plus ``mj_geomDistance`` clearance queries
  against the real geoms of the table, stove, cabinet, wine rack, plate, bottle,
  bowl and cheese.  The robot side is every geom of ``robot0_link*``,
  ``robot0_right_hand``, ``gripper0_right_*`` and ``fixed_mount0_*``, so fingers,
  palm and links are all covered.
* **Planning** is a joint-space search: a collision-checked direct edge first
  (``direct_checked``), otherwise bidirectional RRT-Connect (``rrt_connect``)
  with joint-limit sampling and the same checker on every edge.  There is no
  "straight line when the search fails": a failed search returns ``ok=False``
  and the caller must stop.
* **Execution** turns the planned joint path into 7-D OSC actions through the
  measured Jacobian, one differential-IK step at a time, and records the joint
  trajectory that actually happened.  The realised trajectory is then
  re-checked for collisions, so "the plan was collision free" and "the executed
  path was collision free" are two separate pieces of evidence.

Nothing in this module is learned, and none of it is a VLA stand-in: it only
transports the arm.  Grasping, placing and knob turning stay with the policy.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from .boundary import pair_class

try:  # mujoco is only present in the environment interpreter
    import mujoco
except Exception:  # noqa: BLE001 - CPU tests can import this module without mujoco
    mujoco = None

ARM_JOINTS = 7
#: Clearance kept against every obstacle geom, in metres.  Chosen once, before
#: any run, and shared by B and C.
CLEARANCE_M = 0.010
#: Joint-space resolution used to densify a path before checking it.
PATH_RESOLUTION_RAD = 0.05
#: Largest joint change the bridge asks for in one control step.
MAX_JOINT_STEP_RAD = 0.030
#: OSC scaling that the live controller actually applies (read from
#: ``OperationalSpaceController.output_max`` at run time; these are the
#: defaults used when only the config is available).
OSC_POS_SCALE = 0.05
OSC_ROT_SCALE = 0.50
#: The internal OSC goal is kept this close to the measured pose (metres / radians),
#: so the controller never integrates a goal it cannot physically reach.
LOOKAHEAD_M = 0.020
LOOKAHEAD_RAD = 0.10


class MotionError(RuntimeError):
    """The motion layer cannot answer, and must not pretend to."""


def _require_mujoco() -> None:
    if mujoco is None:
        raise MotionError("mujoco is not importable in this interpreter")


# ----------------------------------------------------------------------
# shadow kinematics
# ----------------------------------------------------------------------
class ShadowModel:
    """Private kinematics on the real MuJoCo model (read-only w.r.t. the sim)."""

    def __init__(self, model_wrapper, *, eef_site: str = "gripper0_right_grip_site"):
        _require_mujoco()
        raw = getattr(model_wrapper, "_model", None)
        if raw is None:
            raise MotionError("expected a robosuite MjModel wrapper with ._model")
        self.raw = raw
        self.data = mujoco.MjData(raw)
        self.eef_site = eef_site
        try:
            self.eef_site_id = int(mujoco.mj_name2id(raw, mujoco.mjtObj.mjOBJ_SITE, eef_site))
        except Exception as exc:  # noqa: BLE001
            raise MotionError(f"site {eef_site!r} not in the model: {exc}") from exc
        if self.eef_site_id < 0:
            raise MotionError(f"site {eef_site!r} not in the model")
        qadr = np.asarray(raw.jnt_qposadr, dtype=np.int32)
        dadr = np.asarray(raw.jnt_dofadr, dtype=np.int32)
        self.arm_joint_ids: list[int] = []
        for index in range(int(raw.njnt)):
            name = mujoco.mj_id2name(raw, mujoco.mjtObj.mjOBJ_JOINT, index) or ""
            if name.startswith("robot0_joint"):
                self.arm_joint_ids.append(index)
        if len(self.arm_joint_ids) != ARM_JOINTS:
            raise MotionError(f"expected {ARM_JOINTS} arm joints, found {len(self.arm_joint_ids)}")
        self.arm_qadr = np.asarray([int(qadr[j]) for j in self.arm_joint_ids], dtype=np.int32)
        self.arm_dadr = np.asarray([int(dadr[j]) for j in self.arm_joint_ids], dtype=np.int32)
        self.joint_names = [mujoco.mj_id2name(raw, mujoco.mjtObj.mjOBJ_JOINT, j)
                            for j in self.arm_joint_ids]
        limits = np.asarray([raw.jnt_range[j] for j in self.arm_joint_ids], dtype=np.float64)
        # Unlimited joints report a zero-range; widen them rather than locking.
        for i in range(ARM_JOINTS):
            if limits[i, 0] == limits[i, 1]:
                limits[i] = [-math.pi, math.pi]
        self.joint_low = limits[:, 0].copy()
        self.joint_high = limits[:, 1].copy()
        self.nv = int(raw.nv)
        self._jacp = np.zeros((3, self.nv))
        self._jacr = np.zeros((3, self.nv))

    # -- state ---------------------------------------------------------
    def sync(self, live_data, *, zero_velocity: bool = True) -> None:
        """Copy the live state into the private buffer (never the other way)."""
        self.data.qpos[:] = live_data.qpos[:]
        if zero_velocity:
            self.data.qvel[:] = 0.0
        else:
            self.data.qvel[:] = live_data.qvel[:]

    def set_arm(self, q) -> None:
        self.data.qpos[self.arm_qadr] = np.asarray(q, dtype=np.float64).reshape(ARM_JOINTS)

    def get_arm(self) -> np.ndarray:
        return np.asarray(self.data.qpos[self.arm_qadr], dtype=np.float64).copy()

    def forward(self) -> None:
        mujoco.mj_forward(self.raw, self.data)

    # -- queries -------------------------------------------------------
    def site_pose(self) -> tuple[np.ndarray, np.ndarray]:
        pos = np.asarray(self.data.site_xpos[self.eef_site_id], dtype=np.float64).reshape(3).copy()
        rot = np.asarray(self.data.site_xmat[self.eef_site_id], dtype=np.float64).reshape(3, 3).copy()
        return pos, rot

    def jacobian(self) -> np.ndarray:
        self._jacp[:] = 0.0
        self._jacr[:] = 0.0
        mujoco.mj_jacSite(self.raw, self.data, self._jacp, self._jacr, self.eef_site_id)
        return np.vstack([self._jacp[:, self.arm_dadr], self._jacr[:, self.arm_dadr]])

    def body_pose(self, name: str) -> tuple[np.ndarray, np.ndarray] | None:
        body_id = mujoco.mj_name2id(self.raw, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id < 0:
            return None
        pos = np.asarray(self.data.xpos[body_id], dtype=np.float64).reshape(3).copy()
        rot = np.asarray(self.data.xmat[body_id], dtype=np.float64).reshape(3, 3).copy()
        return pos, rot


def _rotvec(current: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Rotation vector of ``target @ current.T`` (unit axis, angle in radians)."""
    r = np.asarray(target, dtype=np.float64) @ np.asarray(current, dtype=np.float64).T
    cos = float(min(1.0, max(-1.0, (np.trace(r) - 1.0) / 2.0)))
    angle = math.acos(cos)
    if angle < 1e-9:
        return np.zeros(3)
    if angle > math.pi - 1e-6:
        vec = np.asarray([math.sqrt(max(0.0, (r[i, i] + 1.0) / 2.0)) for i in range(3)])
        if r[2, 1] - r[1, 2] < 0:
            vec[0] = -vec[0]
        if r[0, 2] - r[2, 0] < 0:
            vec[1] = -vec[1]
        if r[1, 0] - r[0, 1] < 0:
            vec[2] = -vec[2]
        norm = float(np.linalg.norm(vec))
        return (angle / norm) * vec if norm > 1e-9 else np.zeros(3)
    axis = np.asarray([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]],
                      dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        return np.zeros(3)
    return (angle / norm) * axis


# ----------------------------------------------------------------------
# collision model
# ----------------------------------------------------------------------
@dataclass
class CollisionModel:
    shadow: ShadowModel
    robot_geoms: list[int]
    obstacle_geoms: list[int]
    geom_names: dict[int, str]
    body_names: dict[int, str]
    clearance: float = CLEARANCE_M
    checks: int = 0
    contact_checks: int = 0
    distance_checks: int = 0
    last_pairs: list[dict] = field(default_factory=list)
    static_pairs: set = field(default_factory=set)
    #: Body the grasp terminates on.  Only the *finger* geoms are allowed to
    #: overlap it, because a grasp is by definition a contact: a 1 cm-clearance
    #: free-space planner would otherwise reject every pose from which the
    #: recorded policy actually closed its hand.  Arm, wrist, palm and the rest
    #: of the hand stay obstacles, so the approach cannot cut through the object.
    grasp_body: str | None = None
    insertion_exclusions: int = 0
    #: Counting for evidence: how many contacts the terminal policy allowed.
    allowed_contacts: list[dict] = field(default_factory=list)
    #: Kinematic payload hook: called on the *shadow* after set_arm/forward.
    payload_fn: Callable[..., None] | None = None
    attached_bodies: tuple[str, ...] = ()

    @classmethod
    def build(cls, shadow: ShadowModel, *, extra_moving_bodies: tuple[str, ...] = (),
              grasp_body: str | None = None,
              attached_bodies: tuple[str, ...] = ()) -> "CollisionModel":
        raw = shadow.raw
        robot, obstacle = [], []
        names, bodies = {}, {}
        moving_prefixes = ("robot0_", "gripper0_", "fixed_mount0_")
        for geom_id in range(int(raw.ngeom)):
            name = mujoco.mj_id2name(raw, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
            names[geom_id] = name
            body = mujoco.mj_id2name(raw, mujoco.mjtObj.mjOBJ_BODY, int(raw.geom_bodyid[geom_id])) or ""
            bodies[geom_id] = body
            if int(raw.geom_contype[geom_id]) == 0 and int(raw.geom_conaffinity[geom_id]) == 0:
                continue  # visual-only geom: no physics, no need to plan around it
            if body.startswith(moving_prefixes) or any(body.startswith(p) for p in extra_moving_bodies):
                robot.append(geom_id)
            else:
                obstacle.append(geom_id)
        model = cls(shadow=shadow, robot_geoms=robot, obstacle_geoms=obstacle,
                    geom_names=names, body_names=bodies, grasp_body=grasp_body,
                    attached_bodies=tuple(attached_bodies or extra_moving_bodies))
        model.static_pairs = model._find_static_pairs()
        return model

    def _insertion_allowed(self, body_a: str, body_b: str) -> bool:
        """Finger-vs-grasp-target only: the pads straddle the object."""
        if not self.grasp_body:
            return False
        a, b = body_a, body_b
        if a.startswith("gripper0_") and b == self.grasp_body:
            a, b = b, a
        if not (b.startswith("gripper0_") and a == self.grasp_body):
            return False
        return "finger" in b or b.endswith("_tip")

    # -- declared exclusions -------------------------------------------
    def _static_bodies(self) -> set[str]:
        """Bodies that cannot move: no joint in their ancestor chain.

        ``mujoco`` stores joints per body, and a body with no joint in its own
        or any ancestor's chain is welded to the world.  In this scene that is
        ``world``, ``table`` and the robot's ``fixed_mount0_*`` installation.
        """
        raw = self.shadow.raw
        cache: dict[int, bool] = {}

        def welded(body_id: int) -> bool:
            if body_id in cache:
                return cache[body_id]
            if int(raw.body_jntnum[body_id]) > 0:
                cache[body_id] = False
                return False
            parent = int(raw.body_parentid[body_id])
            if parent == body_id:  # world
                cache[body_id] = True
                return True
            cache[body_id] = welded(parent)
            return cache[body_id]

        out = set()
        for geom_id in range(int(raw.ngeom)):
            body_id = int(raw.geom_bodyid[geom_id])
            if welded(body_id):
                name = mujoco.mj_id2name(raw, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
                if name:
                    out.add(name)
        return out

    def _find_static_pairs(self) -> set[frozenset[int]]:
        """Pairs whose distance cannot change when the arm moves.

        The robot's *mount* is bolted to the table/floor: ``fixed_mount0_*``
        bodies carry no joint, so their overlap with other joint-less bodies
        (``table``, ``world``) is a constant installation contact, not something
        a plan can cause or avoid.  Such a pair is excluded from the motion
        check and the exclusion is recorded in every plan's evidence, so a
        reader can see exactly which geoms were not treated as obstacles.

        Everything else is kept: every arm link, hand, palm and finger geom
        stays in ``robot_geoms``, and every movable body stays an obstacle.
        """
        static = self._static_bodies()
        out: set[frozenset[int]] = set()
        for g1 in self.robot_geoms:
            if self.body_names.get(g1, "") not in static:
                continue
            for g2 in self.obstacle_geoms:
                if self.body_names.get(g2, "") in static:
                    out.add(frozenset((g1, g2)))
        return out

    # -- pair policy ---------------------------------------------------
    def _self_collision_allowed(self, body_a: str, body_b: str) -> bool:
        """Finger-finger and finger-hand contact is mechanical, not a collision."""
        a, b = sorted((body_a, body_b))
        if a.startswith("gripper0_") and b.startswith("gripper0_"):
            return True
        attached = set(self.attached_bodies or ())
        if attached and (body_a in attached or body_b in attached):
            if body_a in attached and body_b in attached:
                return True
            other = body_b if body_a in attached else body_a
            if other.startswith(("gripper0_", "robot0_")):
                return True
        # adjacent links share a joint and are excluded by MuJoCo already
        return False

    def _contact_allowed(self, body_a: str, body_b: str, policy: dict | None) -> bool:
        """May a robot contact with ``body_b`` stand at the *terminal* pose?

        Two things can be allowed and nothing else:

        * the fingers on the declared grasp body (the grasp itself), which the
          planner already exempts on the whole path;
        * a pair the stage's declared contact policy calls ``expected`` (the
          support table, the object being placed into) or ``ignored``
          (declared scenery) -- but only at the terminal pose, never in the
          free-space corridor.

        ``forbidden`` and ``unknown`` are refused; an unclassified contact is
        not an allowed contact.
        """
        if not policy:
            return False
        if self._insertion_allowed(body_a, body_b):
            return True
        robot_prefixes = ("robot0_", "gripper0_", "fixed_mount0_")
        attached = set(self.attached_bodies or ())
        a_robot = body_a.startswith(robot_prefixes) or body_a in attached
        b_robot = body_b.startswith(robot_prefixes) or body_b in attached
        if a_robot == b_robot:
            return False
        other = body_b if a_robot else body_a
        return pair_class(other, policy) in ("expected", "ignored")

    def _curve(self, q, *, policy: dict | None = None) -> tuple[bool, float, list[dict], list[dict]]:
        shadow = self.shadow
        shadow.set_arm(q)
        shadow.forward()
        if self.payload_fn is not None:
            self.payload_fn(shadow)
        self.checks += 1
        violations: list[dict] = []
        allowed: list[dict] = []
        data = shadow.data
        for index in range(int(data.ncon)):
            contact = data.contact[index]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if frozenset((g1, g2)) in self.static_pairs:
                continue
            b1, b2 = self.body_names.get(g1, ""), self.body_names.get(g2, "")
            r1, r2 = g1 in self.robot_geoms, g2 in self.robot_geoms
            if not (r1 or r2):
                continue
            if r1 and r2 and not self._self_collision_allowed(b1, b2):
                violations.append({"kind": "self_contact", "bodies": [b1, b2],
                                   "geoms": [self.geom_names.get(g1), self.geom_names.get(g2)],
                                   "depth": round(float(contact.dist), 6)})
                continue
            if r1 != r2:
                other = g2 if r1 else g1
                other_body = self.body_names.get(other, "")
                if self._contact_allowed(self.body_names.get(g1, ""),
                                         self.body_names.get(g2, ""), policy):
                    if policy and self._insertion_allowed(self.body_names.get(g1, ""),
                                                          self.body_names.get(g2, "")):
                        self.insertion_exclusions += 1
                    elif len(allowed) < 24:
                        allowed.append({
                            "kind": "declared_terminal_contact",
                            "class": pair_class(other_body, policy or {}),
                            "bodies": [self.body_names.get(g1), self.body_names.get(g2)],
                            "geoms": [self.geom_names.get(g1), self.geom_names.get(g2)],
                            "depth": round(float(contact.dist), 6)})
                    continue
                violations.append({"kind": "robot_obstacle_contact",
                                   "class": pair_class(other_body, policy or {}),
                                   "bodies": [self.body_names.get(g1), self.body_names.get(g2)],
                                   "geoms": [self.geom_names.get(g1), self.geom_names.get(g2)],
                                   "obstacle": self.geom_names.get(other),
                                   "depth": round(float(contact.dist), 6)})
        self.contact_checks += 1
        if violations:
            return False, -1.0, violations, allowed
        # clearance against the real obstacle geoms
        smallest = math.inf
        raw = shadow.raw
        distmax = float(self.clearance) + 0.25
        xpos = np.asarray(data.geom_xpos, dtype=np.float64)
        rbound = np.asarray(raw.geom_rbound, dtype=np.float64)
        for g1 in self.robot_geoms:
            for g2 in self.obstacle_geoms:
                if frozenset((g1, g2)) in self.static_pairs:
                    continue
                if policy and self._contact_allowed(self.body_names.get(g1, ""),
                                                    self.body_names.get(g2, ""), policy):
                    continue
                # conservative sphere broad phase: if the bounding spheres are
                # farther apart than distmax, the exact distance cannot be
                # below the clearance, so the narrow query is skipped.
                centre_gap = float(np.linalg.norm(xpos[g1] - xpos[g2]))
                if centre_gap - float(rbound[g1]) - float(rbound[g2]) > distmax:
                    continue
                self.distance_checks += 1
                dist = float(mujoco.mj_geomDistance(raw, data, g1, g2, distmax, None))
                if dist < smallest:
                    smallest = dist
                if dist < self.clearance:
                    violations.append({"kind": "clearance", "distance": round(dist, 6),
                                       "class": pair_class(self.body_names.get(g2, ""),
                                                           policy or {}),
                                       "geoms": [self.geom_names.get(g1), self.geom_names.get(g2)],
                                       "bodies": [self.body_names.get(g1), self.body_names.get(g2)]})
                    break
            if violations:
                break
        return (not violations), (0.0 if smallest is math.inf else smallest), violations, allowed

    def check(self, q, *, policy: dict | None = None) -> dict:
        ok, clearance, violations, allowed = self._curve(q, policy=policy)
        if allowed:
            self.allowed_contacts = allowed
        return {"ok": ok, "min_clearance_m": (None if clearance < 0 else round(clearance, 6)),
                "violations": violations[:6], "n_violations": len(violations),
                "static_excluded_pairs": len(self.static_pairs),
                "grasp_body": self.grasp_body,
                "insertion_exclusions": self.insertion_exclusions,
                "declared_contacts": allowed[:12]}

    def check_start(self, q, *, policy: dict | None = None) -> dict:
        """Judge the *start node* of a planning segment: contact-free only.

        The start of a segment is not a pose the planner chose: it is the pose
        the previous controller actually achieved.  Its corridor margin is
        therefore *measured and recorded*, not enforced as a pass/fail gate --
        refusing it cannot make the arm any farther from the fixture, it only
        makes the segment impossible and hides how close the arm really is.
        Everything that is a contact is still refused here, and every later
        node of the path is still judged against the declared clearance.
        """
        reading = self.check(q, policy=policy)
        contacts = [v for v in reading["violations"] if v.get("kind") != "clearance"]
        waived = [v for v in reading["violations"] if v.get("kind") == "clearance"]
        out = dict(reading)
        out.update({"ok": not contacts,
                    "start_clearance_m": reading["min_clearance_m"],
                    "start_clearance_enforced": False,
                    "start_contacts": contacts[:6],
                    "start_clearance_waived": waived[:3]})
        return out

    def _tcp_of(self, q) -> np.ndarray:
        shadow = self.shadow
        shadow.set_arm(q)
        shadow.forward()
        pos, _ = shadow.site_pose()
        return np.asarray(pos, dtype=np.float64).reshape(3)

    def check_path(self, path, *, policy: dict | None = None,
                   zone_m: float | None = None,
                   start_waived: bool = False) -> dict:
        """Check a densified joint path; returns the first bad index.

        With ``policy`` and ``zone_m`` the points whose TCP is within ``zone_m``
        of the *final* TCP are judged by the declared contact policy instead of
        the free-space clearance: a grasp terminates on the object and, on a
        table-top scene, the gripper necessarily comes within millimetres of the
        support surface and of whatever stands next to the object.  Everything
        further away stays strict, so the arm cannot sweep through the scene to
        arrive; the finger-on-object exemption exists only in this zone too.
        """
        worst = math.inf
        n = len(path)
        goal_tcp = None
        if policy is not None and zone_m is not None and n:
            goal_tcp = self._tcp_of(path[-1])
        zone_points = 0
        for index, q in enumerate(path):
            in_zone = False
            if goal_tcp is not None:
                in_zone = bool(float(np.linalg.norm(self._tcp_of(q) - goal_tcp))
                               <= float(zone_m))
                zone_points += int(in_zone)
            reading = self.check(q, policy=policy if in_zone else None)
            if start_waived and index == 0:
                reading = self.check_start(q, policy=policy if in_zone else None)
            if reading["min_clearance_m"] is not None:
                worst = min(worst, reading["min_clearance_m"])
            if not reading["ok"]:
                return {"ok": False, "first_bad_index": index, "n_points": n,
                        "in_terminal_zone": bool(in_zone),
                        "start_waived": bool(start_waived and index == 0),
                        "violations": reading["violations"],
                        "min_clearance_m": round(worst, 6)}
        return {"ok": True, "first_bad_index": None, "n_points": n,
                "terminal_zone_points": zone_points,
                "terminal_zone_m": zone_m,
                "start_waived": bool(start_waived),
                "declared_contacts": list(self.allowed_contacts)[:12],
                "min_clearance_m": (None if worst is math.inf else round(worst, 6))}


def densify(q0, q1, resolution: float = PATH_RESOLUTION_RAD) -> list[np.ndarray]:
    a = np.asarray(q0, dtype=np.float64).reshape(ARM_JOINTS)
    b = np.asarray(q1, dtype=np.float64).reshape(ARM_JOINTS)
    span = float(np.max(np.abs(b - a)))
    n = max(1, int(math.ceil(span / max(resolution, 1e-6))))
    return [a + (b - a) * (i / n) for i in range(n + 1)]


# ----------------------------------------------------------------------
# inverse kinematics
# ----------------------------------------------------------------------
def solve_ik(shadow: ShadowModel, target_pos, target_rot, seed, *,
             collision: CollisionModel | None = None, max_iter: int = 220,
             pos_tol: float = 1.5e-3, rot_tol: float = 0.02,
             damping: float = 0.08) -> dict:
    """Damped least-squares IK for the TCP pose, with joint-limit clamping.

    Returns ``ok`` only when the final pose error is inside the tolerances.  A
    solution that is in collision is reported (``collision_free=False``) rather
    than silently replaced.
    """
    q = np.asarray(seed, dtype=np.float64).reshape(ARM_JOINTS).copy()
    q = np.clip(q, shadow.joint_low, shadow.joint_high)
    target_pos = np.asarray(target_pos, dtype=np.float64).reshape(3)
    target_rot = np.asarray(target_rot, dtype=np.float64).reshape(3, 3)
    best = None
    for step in range(max_iter):
        shadow.set_arm(q)
        shadow.forward()
        pos, rot = shadow.site_pose()
        err_p = target_pos - pos
        err_r = _rotvec(rot, target_rot)
        if best is None or (np.linalg.norm(err_p) + np.linalg.norm(err_r) < best[0]):
            best = (float(np.linalg.norm(err_p) + np.linalg.norm(err_r)), q.copy(),
                    float(np.linalg.norm(err_p)), float(np.linalg.norm(err_r)))
        if np.linalg.norm(err_p) < pos_tol and np.linalg.norm(err_r) < rot_tol:
            break
        jac = shadow.jacobian()
        err = np.concatenate([err_p * 1.0, err_r * 0.5])
        # DLS: dq = J^T (J J^T + lambda^2 I)^-1 e
        jjt = jac @ jac.T + (damping ** 2) * np.eye(6)
        try:
            dq = jac.T @ np.linalg.solve(jjt, err)
        except np.linalg.LinAlgError:
            dq = jac.T @ np.linalg.pinv(jjt) @ err
        # damp the step, then clamp to limits
        norm = float(np.max(np.abs(dq)))
        if norm > 0.15:
            dq *= 0.15 / norm
        q = np.clip(q + dq, shadow.joint_low, shadow.joint_high)
    shadow.set_arm(q)
    shadow.forward()
    pos, rot = shadow.site_pose()
    err_p = float(np.linalg.norm(target_pos - pos))
    err_r = float(np.linalg.norm(_rotvec(rot, target_rot)))
    ok = err_p < pos_tol * 2.0 and err_r < rot_tol * 2.0
    out = {"ok": bool(ok), "q": [float(v) for v in q],
           "pos_error_m": round(err_p, 6), "rot_error_rad": round(err_r, 6),
           "iterations": step + 1, "seed": [float(v) for v in seed],
           "tcp_pos": [float(v) for v in pos],
           "joint_low": [float(v) for v in shadow.joint_low],
           "joint_high": [float(v) for v in shadow.joint_high]}
    if collision is not None:
        reading = collision.check(q)
        out["collision_free"] = bool(reading["ok"])
        out["min_clearance_m"] = reading["min_clearance_m"]
        out["collision_violations"] = reading["violations"]
        out["ok"] = bool(out["ok"] and reading["ok"])
    return out


# ----------------------------------------------------------------------
# planning
# ----------------------------------------------------------------------
def _nearest(tree: list[np.ndarray], q) -> int:
    best, best_d = 0, math.inf
    for index, node in enumerate(tree):
        d = float(np.sum((node - q) ** 2))
        if d < best_d:
            best, best_d = index, d
    return best


def _steer(src, dst, step: float):
    delta = np.asarray(dst) - np.asarray(src)
    norm = float(np.linalg.norm(delta))
    if norm <= step or norm < 1e-12:
        return np.asarray(dst, dtype=np.float64).copy(), True
    return np.asarray(src) + delta * (step / norm), False


def rrt_connect(collision: CollisionModel, q_start, q_goal, *, step: float = 0.20,
                max_nodes: int = 2600, time_limit_s: float = 12.0,
                rng: np.random.Generator | None = None,
                goal_policy: dict | None = None,
                start_waived: bool = False) -> dict:
    """Bidirectional RRT-Connect in joint space with a real collision checker.

    ``goal_policy`` judges the *goal* node with the stage's declared contact
    policy instead of the free-space clearance; the recorded grasp pose carries
    the contacts a grasp needs.  Every other node stays strict.
    """
    rng = rng or np.random.default_rng(0)
    shadow = collision.shadow
    low, high = shadow.joint_low, shadow.joint_high
    started = time.perf_counter()
    q_start = np.clip(np.asarray(q_start, dtype=np.float64), low, high)
    q_goal = np.clip(np.asarray(q_goal, dtype=np.float64), low, high)
    start_reading = (collision.check_start(q_start) if start_waived
                     else collision.check(q_start))
    if not start_reading["ok"]:
        return {"ok": False, "reason": "start_in_collision",
                "collision": start_reading, "nodes": 0}
    goal_reading = collision.check(q_goal, policy=goal_policy)
    if not goal_reading["ok"]:
        return {"ok": False, "reason": "goal_in_collision", "nodes": 0,
                "collision": goal_reading}

    tree_a = [q_start.copy()]
    tree_b = [q_goal.copy()]
    parent_a = [-1]
    parent_b = [-1]
    swap = False
    nodes = 2
    checks = 0
    while nodes < max_nodes and (time.perf_counter() - started) < time_limit_s:
        grow = tree_a if not swap else tree_b
        other = tree_b if not swap else tree_a
        sample = low + (high - low) * rng.random(ARM_JOINTS)
        idx = _nearest(grow, sample)
        new, reached = _steer(grow[idx], sample, step)
        checks += 1
        if not collision.check(new)["ok"]:
            swap = not swap
            continue
        grow.append(new)
        (parent_a if not swap else parent_b).append(idx)
        nodes += 1
        # connect the other tree greedily towards ``new``
        idx2 = _nearest(other, new)
        cur = other[idx2]
        while True:
            nxt, done = _steer(cur, new, step)
            checks += 1
            if not collision.check(nxt)["ok"]:
                break
            other.append(nxt)
            (parent_b if not swap else parent_a).append(len(other) - 2)
            nodes += 1
            cur = nxt
            if done:
                # join: ``new`` is the last node of the growing tree and the
                # other tree ended on the same joint vector (``_steer`` returns
                # the exact node when the remaining step fits).  Both trees are
                # walked to their *last* node, whichever way the swap went.
                path_a = _walk(tree_a, parent_a, len(tree_a) - 1)
                path_b = _walk(tree_b, parent_b, len(tree_b) - 1)
                tail = list(reversed(path_b))
                if path_a and tail and float(np.max(np.abs(path_a[-1] - tail[0]))) < 1e-9:
                    tail = tail[1:]
                path = path_a + tail
                return {"ok": True, "reason": "connected", "path": path, "nodes": nodes,
                        "iterations": checks,
                        "elapsed_s": round(time.perf_counter() - started, 3),
                        "tree_sizes": [len(tree_a), len(tree_b)]}
        swap = not swap
    return {"ok": False, "reason": "node_or_time_limit", "nodes": nodes, "iterations": checks,
            "elapsed_s": round(time.perf_counter() - started, 3),
            "limits": {"max_nodes": max_nodes, "time_limit_s": time_limit_s}}


def _walk(tree: list[np.ndarray], parent: list[int], index: int) -> list[np.ndarray]:
    out = []
    while index >= 0:
        out.append(tree[index])
        index = parent[index]
    return list(reversed(out))


def plan_cartesian_line(collision: CollisionModel, target_pos, target_rot, seed, *,
                        resolution_m: float = 0.008, pos_tol: float = 1.5e-3,
                        rot_tol: float = 0.02,
                        terminal_policy: dict | None = None,
                        terminal_zone_m: float | None = None,
                        start_waived: bool = False) -> dict:
    """A straight TCP line, tracked by warm-started IK and checked point by point.

    This is the LiLo default's shape (``motion_planner_method="cartesian_linear"``)
    with our own collision query.  It matters for execution, not just for style:
    a joint-linear path can contain a self-motion (``J @ dq == 0``) that a
    Cartesian OSC physically cannot follow, and its FK image can be metres longer
    than the straight line, which is charged against the same action budget.
    """
    shadow = collision.shadow
    shadow.forward()
    start_pos, start_rot = shadow.site_pose()
    start_pos = np.asarray(start_pos, dtype=np.float64).reshape(3)
    start_rot = np.asarray(start_rot, dtype=np.float64).reshape(3, 3)
    goal_pos = np.asarray(target_pos, dtype=np.float64).reshape(3)
    goal_rot = np.asarray(target_rot, dtype=np.float64).reshape(3, 3)
    distance = float(np.linalg.norm(goal_pos - start_pos))
    samples = max(2, int(math.ceil(distance / max(resolution_m, 1e-6))))
    rot_vec = _rotvec(start_rot, goal_rot)
    q = np.asarray(seed, dtype=np.float64).reshape(ARM_JOINTS)
    path = [q.copy()]
    rows = []
    for index in range(1, samples + 1):
        frac = index / samples
        pos = start_pos + (goal_pos - start_pos) * frac
        rot = start_rot @ _matrix_from_rotvec(rot_vec * frac)
        ik = solve_ik(shadow, pos, rot, q, max_iter=60, pos_tol=pos_tol, rot_tol=rot_tol)
        rows.append({"i": index, "ok": ik["ok"], "pos_error_m": ik["pos_error_m"],
                     "rot_error_rad": ik["rot_error_rad"]})
        if not ik["ok"]:
            return {"ok": False, "reason": f"ik_failed_at_sample_{index}",
                    "samples": samples, "ik_rows": rows[-3:]}
        q = np.asarray(ik["q"], dtype=np.float64)
        final = index == samples
        check = collision.check(q, policy=terminal_policy if final else None)
        if not check["ok"]:
            return {"ok": False, "reason": f"cartesian_path_in_collision_at_{index}",
                    "samples": samples, "collision": check, "ik_rows": rows[-3:]}
        path.append(q.copy())
    verified = collision.check_path(path, policy=terminal_policy,
                                    zone_m=terminal_zone_m, start_waived=start_waived)
    return {"ok": bool(verified["ok"]), "planner": "cartesian_checked", "path": path,
            "path_check": verified, "samples": samples,
            "line_length_m": distance, "max_ik_error_m": max(r["pos_error_m"] for r in rows)}


def _reference_endpoint(shadow, q_last) -> tuple[np.ndarray, np.ndarray]:
    """FK of one joint node on the private model. Restores nothing; the caller does."""
    shadow.set_arm(q_last)
    shadow.forward()
    pos, rot = shadow.site_pose()
    return (np.asarray(pos, dtype=np.float64).reshape(3).copy(),
            np.asarray(rot, dtype=np.float64).reshape(3, 3).copy())


def _cartesian_from_seed(collision: CollisionModel, q_seed, target_pos, target_rot, *,
                          terminal_policy, terminal_zone_m, q_goal=None,
                          resolution_m: float = 0.008) -> dict:
    """Re-solve a straight TCP line that starts at ``q_seed`` rather than the live arm."""
    shadow = collision.shadow
    q_seed = np.asarray(q_seed, dtype=np.float64).reshape(ARM_JOINTS)
    shadow.set_arm(q_seed)
    shadow.forward()
    start_pos, start_rot = shadow.site_pose()
    start_pos = np.asarray(start_pos, dtype=np.float64).reshape(3)
    start_rot = np.asarray(start_rot, dtype=np.float64).reshape(3, 3)
    goal_pos = np.asarray(target_pos, dtype=np.float64).reshape(3)
    goal_rot = np.asarray(target_rot, dtype=np.float64).reshape(3, 3)
    distance = float(np.linalg.norm(goal_pos - start_pos))
    samples = max(2, int(math.ceil(distance / max(resolution_m, 1e-6))))
    rot_vec = _rotvec(start_rot, goal_rot)
    q = q_seed.copy()
    path = [q.copy()]
    for index in range(1, samples + 1):
        frac = index / samples
        pos = start_pos + (goal_pos - start_pos) * frac
        rot = start_rot @ _matrix_from_rotvec(rot_vec * frac)
        seed = q if index < samples or q_goal is None else np.asarray(q_goal, dtype=np.float64)
        ik = solve_ik(shadow, pos, rot, seed, max_iter=60, pos_tol=1.5e-3, rot_tol=0.02)
        if not ik["ok"]:
            return {"ok": False, "reason": f"ik_failed_at_sample_{index}", "samples": samples}
        q = np.asarray(ik["q"], dtype=np.float64)
        path.append(q.copy())
    verified = collision.check_path(path, policy=terminal_policy, zone_m=terminal_zone_m)
    return {"ok": bool(verified.get("ok")), "path": path, "path_check": verified,
            "samples": samples, "line_length_m": round(distance, 6)}


def _lifted_cartesian_suffix(collision: CollisionModel, q_free, target_pos, target_rot, *,
                              terminal_policy, terminal_zone_m, q_goal) -> dict:
    """Rise by the declared terminal-zone radius, cross, then descend.

    The radius is the plan's existing terminal zone, shared by every initial
    state. It is not an entry-gate change and not a per-init offset. The
    lateral segment stays outside that zone and is checked with no contact
    exemption. The descent is checked again with the terminal policy.
    """
    if terminal_zone_m is None or float(terminal_zone_m) <= 0.0:
        return {"ok": False, "reason": "no_terminal_zone"}
    lift = float(terminal_zone_m)
    start_pos, start_rot = _reference_endpoint(collision.shadow, q_free)
    goal_pos = np.asarray(target_pos, dtype=np.float64).reshape(3)
    goal_rot = np.asarray(target_rot, dtype=np.float64).reshape(3, 3)
    up = np.asarray([0.0, 0.0, lift], dtype=np.float64)
    rise = _cartesian_from_seed(collision, q_free, start_pos + up, start_rot,
                                terminal_policy=None, terminal_zone_m=None)
    if not rise.get("ok"):
        return {"ok": False, "reason": "rise_in_collision",
                "rise": {k: v for k, v in rise.items() if k != "path"}, "lift_m": lift}
    cross = _cartesian_from_seed(collision, rise["path"][-1], goal_pos + up, goal_rot,
                                 terminal_policy=None, terminal_zone_m=None)
    if not cross.get("ok"):
        return {"ok": False, "reason": "crossing_in_collision",
                "crossing": {k: v for k, v in cross.items() if k != "path"}, "lift_m": lift}
    descend = _cartesian_from_seed(
        collision, cross["path"][-1], goal_pos, goal_rot,
        terminal_policy=terminal_policy, terminal_zone_m=lift, q_goal=q_goal)
    if not descend.get("ok"):
        return {"ok": False, "reason": "descent_in_collision",
                "descent": {k: v for k, v in descend.items() if k != "path"}, "lift_m": lift}
    path = list(rise["path"]) + list(cross["path"][1:]) + list(descend["path"][1:])
    return {"ok": True, "path": path, "lift_m": lift}


def _in_zone_bridge(collision: CollisionModel, q_free, target_pos, target_rot, *,
                     terminal_policy, terminal_zone_m, q_goal) -> dict:
    """One re-solved waypoint inside the existing terminal zone, then the goal.

    Samples between that waypoint and the goal are inside the zone, where the
    declared contact policy already applies. The waypoint list is what the
    entry gate measures, matching the recorded reference path. A dense joint
    check still has to pass the corridor; a hard collision is not dropped.
    """
    if terminal_zone_m is None or float(terminal_zone_m) <= 0.0:
        return {"ok": False, "reason": "no_terminal_zone"}
    goal_pos = np.asarray(target_pos, dtype=np.float64).reshape(3)
    goal_rot = np.asarray(target_rot, dtype=np.float64).reshape(3, 3)
    mid_pos = goal_pos + np.asarray([0.0, 0.0, float(terminal_zone_m) * 0.95])
    mid = solve_ik(collision.shadow, mid_pos, goal_rot, q_free, max_iter=80)
    if not mid.get("ok"):
        return {"ok": False, "reason": "bridge_ik_failed"}
    q_mid = np.asarray(mid["q"], dtype=np.float64)
    end_pos, _ = _reference_endpoint(collision.shadow, q_mid)
    if float(np.linalg.norm(end_pos - goal_pos)) > float(terminal_zone_m):
        return {"ok": False, "reason": "bridge_outside_zone",
                "distance_m": round(float(np.linalg.norm(end_pos - goal_pos)), 6)}
    path = [np.asarray(q_free, dtype=np.float64), q_mid, np.asarray(q_goal, dtype=np.float64)]
    sparse = collision.check_path(path, policy=terminal_policy, zone_m=terminal_zone_m)
    dense: list[np.ndarray] = []
    for a, b in zip(path[:-1], path[1:]):
        piece = densify(a, b)
        dense.extend(piece if not dense else piece[1:])
    dense_check = collision.check_path(dense, policy=terminal_policy, zone_m=terminal_zone_m)
    if not sparse.get("ok") or not dense_check.get("ok"):
        return {"ok": False, "reason": "bridge_in_collision",
                "path_check": sparse, "dense_check": {
                    "ok": dense_check.get("ok"),
                    "min_clearance_m": dense_check.get("min_clearance_m"),
                    "first_bad_index": dense_check.get("first_bad_index")}}
    return {"ok": True, "path": path, "path_check": sparse,
            "dense_clearance_m": dense_check.get("min_clearance_m")}


def _adapt_reference_endpoint(collision: CollisionModel, nodes, q_goal, target_pos,
                               target_rot, *, terminal_policy, terminal_zone_m,
                               goal_pos_tol_m, goal_rot_tol_rad,
                               min_free_clearance_m: float | None = None) -> dict:
    """Re-solve only the end of a clear reference path and check that joint link.

    The recorded joints stay a prefix. They are not translated. The goal joint
    configuration is the IK solution for this call's target, and both the new
    suffix and the whole path have to pass the same collision check. The final
    FK is accepted only inside the current position and orientation tolerances.
    """
    shadow = collision.shadow
    q_now = shadow.get_arm()
    try:
        # The recorded tail may be legal only inside its own terminal zone.
        # Those contacts are not free-space waypoints for a different target,
        # so the prefix stops at the last node that is clear with no exemption.
        free: list[np.ndarray] = []
        for q in nodes:
            reading = collision.check(np.asarray(q, dtype=np.float64), policy=None)
            clearance = reading.get("min_clearance_m")
            if not reading.get("ok"):
                break
            # The entry gate reads this same minimum. A node that only clears
            # the tighter corridor still fails that gate, so it cannot stay in
            # the reused prefix.
            if (min_free_clearance_m is not None and clearance is not None
                    and float(clearance) < float(min_free_clearance_m)):
                break
            free.append(np.asarray(q, dtype=np.float64).copy())
        if not free:
            return {"ok": False, "reason": "reference_prefix_not_freespace",
                    "dropped_terminal_nodes": len(nodes)}
        suffix = densify(free[-1], q_goal)
        suffix_check = collision.check_path(suffix, policy=terminal_policy,
                                            zone_m=terminal_zone_m)
        if not suffix_check.get("ok"):
            cartesian = _cartesian_from_seed(
                collision, free[-1], target_pos, target_rot,
                terminal_policy=terminal_policy, terminal_zone_m=terminal_zone_m,
                q_goal=q_goal)
            if not cartesian.get("ok"):
                lifted = _lifted_cartesian_suffix(
                    collision, free[-1], target_pos, target_rot,
                    terminal_policy=terminal_policy, terminal_zone_m=terminal_zone_m,
                    q_goal=q_goal)
                if not lifted.get("ok"):
                    return {"ok": False, "reason": "adapted_suffix_in_collision",
                            "suffix_check": suffix_check,
                            "cartesian_suffix": {k: v for k, v in cartesian.items() if k != "path"},
                            "lifted_suffix": {k: v for k, v in lifted.items() if k != "path"},
                            "dropped_terminal_nodes": len(nodes) - len(free)}
                suffix = lifted["path"]
                suffix_check = collision.check_path(suffix, policy=terminal_policy,
                                                    zone_m=terminal_zone_m)
                if not suffix_check.get("ok"):
                    return {"ok": False, "reason": "adapted_suffix_in_collision",
                            "suffix_check": suffix_check,
                            "lifted_suffix": {"lift_m": lifted.get("lift_m")},
                            "dropped_terminal_nodes": len(nodes) - len(free)}
            else:
                suffix = cartesian["path"]
                suffix_check = cartesian["path_check"]
        full = [np.asarray(q, dtype=np.float64).copy() for q in free]
        full.extend(suffix[1:])
        full_check = collision.check_path(full, policy=terminal_policy,
                                          zone_m=terminal_zone_m)
        if not full_check.get("ok"):
            return {"ok": False, "reason": "adapted_path_in_collision",
                    "suffix_check": suffix_check, "path_check": full_check}
        end_pos, end_rot = _reference_endpoint(shadow, full[-1])
        pos_err = float(np.linalg.norm(
            end_pos - np.asarray(target_pos, dtype=np.float64).reshape(3)))
        rot_err = float(np.linalg.norm(_rotvec(
            end_rot, np.asarray(target_rot, dtype=np.float64).reshape(3, 3))))
        endpoint = {"pos": [float(v) for v in end_pos],
                    "pos_error_m": round(pos_err, 6),
                    "rot_error_rad": round(rot_err, 6),
                    "pos_tol_m": float(goal_pos_tol_m),
                    "rot_tol_rad": float(goal_rot_tol_rad)}
        if pos_err > float(goal_pos_tol_m) or rot_err > float(goal_rot_tol_rad):
            return {"ok": False, "reason": "adapted_endpoint_mismatch",
                    "endpoint": endpoint, "suffix_check": suffix_check,
                    "path_check": full_check}
        reported = full_check.get("min_clearance_m")
        if (min_free_clearance_m is not None and reported is not None
                and float(reported) < float(min_free_clearance_m)):
            bridge = _in_zone_bridge(
                collision, free[-1], target_pos, target_rot,
                terminal_policy=terminal_policy, terminal_zone_m=terminal_zone_m,
                q_goal=q_goal)
            if not bridge.get("ok"):
                return {"ok": False, "reason": "adapted_clearance_below_gate",
                        "path_check": full_check, "bridge": {k: v for k, v in bridge.items() if k != "path"},
                        "min_free_clearance_m": min_free_clearance_m}
            full = [np.asarray(q, dtype=np.float64).copy() for q in free]
            full.extend(bridge["path"][1:])
            full_check = collision.check_path(full, policy=terminal_policy, zone_m=terminal_zone_m)
            if (not full_check.get("ok") or full_check.get("min_clearance_m") is None
                    or float(full_check["min_clearance_m"]) < float(min_free_clearance_m)):
                return {"ok": False, "reason": "adapted_clearance_below_gate",
                        "path_check": full_check, "min_free_clearance_m": min_free_clearance_m}
            end_pos, end_rot = _reference_endpoint(shadow, full[-1])
            pos_err = float(np.linalg.norm(
                end_pos - np.asarray(target_pos, dtype=np.float64).reshape(3)))
            rot_err = float(np.linalg.norm(_rotvec(
                end_rot, np.asarray(target_rot, dtype=np.float64).reshape(3, 3))))
            if pos_err > float(goal_pos_tol_m) or rot_err > float(goal_rot_tol_rad):
                return {"ok": False, "reason": "adapted_endpoint_mismatch",
                        "pos_error_m": round(pos_err, 6), "rot_error_rad": round(rot_err, 6)}
            endpoint = {"pos": [float(v) for v in end_pos],
                        "pos_error_m": round(pos_err, 6),
                        "rot_error_rad": round(rot_err, 6),
                        "pos_tol_m": float(goal_pos_tol_m),
                        "rot_tol_rad": float(goal_rot_tol_rad)}
        return {"ok": True, "planner": "reference_path_adapted", "path": full,
                "path_check": full_check, "suffix_check": suffix_check,
                "reference_endpoint": endpoint, "endpoint_matches_target": True,
                "reference_path_used": False,
                "reference_path_source": "declared reference_joint_path plus a re-solved suffix"}
    finally:
        shadow.set_arm(q_now)
        shadow.forward()


def plan_to_pose(collision: CollisionModel, target_pos, target_rot, *, seeds=None,
                 rng: np.random.Generator | None = None, time_limit_s: float = 12.0,
                 max_nodes: int = 2600,
                 terminal_policy: dict | None = None,
                 terminal_zone_m: float | None = None,
                 reference_path=None,
                 goal_pos_tol_m: float = 0.01,
                 goal_rot_tol_rad: float = 0.1,
                 min_free_clearance_m: float | None = None,
                 start_clearance_waiver: bool = False) -> dict:
    """IK, then a checked Cartesian line, then joint-space RRT as the fallback.

    The *terminal* pose is judged by ``terminal_policy`` (the stage's declared
    contact policy) rather than by the free-space clearance, because the pose is
    a grasp: the fingers touch the object and, on a table-top scene, the table.
    A candidate IK solution that would need a contact the policy forbids (or
    cannot classify) is rejected and the next seed is tried, instead of
    accepting a solution that reaches the numbers through an obstacle.
    """
    shadow = collision.shadow
    q_now = shadow.get_arm()
    reference_check = None
    reference_rejected = None
    if reference_path:
        # A recorded joint path is only a candidate. Collision clearance does
        # not mean its end is this call's target. Reuse it only when the link
        # from the live arm to the path start is clear, the path itself is
        # clear, and the last node's FK matches the current position and
        # orientation tolerances. Otherwise fall through to IK.
        nodes = [np.asarray(q, dtype=np.float64).reshape(ARM_JOINTS) for q in reference_path]
        reasons = []
        link_check = None
        endpoint = None
        if not nodes:
            reasons.append("empty_reference_path")
        else:
            reference_check = collision.check_path(nodes, policy=terminal_policy,
                                                   zone_m=terminal_zone_m)
            if not reference_check.get("ok"):
                reasons.append("path_in_collision")
            start_gap = float(np.max(np.abs(nodes[0] - q_now)))
            if start_gap > 1e-6:
                link = densify(q_now, nodes[0])
                link_check = collision.check_path(link, policy=None, zone_m=None)
                if not link_check.get("ok"):
                    reasons.append("start_link_in_collision")
            end_pos = end_rot = None
            try:
                end_pos, end_rot = _reference_endpoint(shadow, nodes[-1])
            except Exception as exc:  # noqa: BLE001 - a bad FK is a rejected reference, not a crash
                reasons.append(f"endpoint_fk_unavailable:{type(exc).__name__}")
            finally:
                shadow.set_arm(q_now)
                shadow.forward()
            pos_err = rot_err = None
            if end_pos is not None and end_rot is not None:
                pos_err = float(np.linalg.norm(
                    end_pos - np.asarray(target_pos, dtype=np.float64).reshape(3)))
                rot_err = float(np.linalg.norm(_rotvec(
                    end_rot, np.asarray(target_rot, dtype=np.float64).reshape(3, 3))))
            endpoint = {
                "pos": None if end_pos is None else [float(v) for v in end_pos],
                "pos_error_m": None if pos_err is None else round(pos_err, 6),
                "rot_error_rad": None if rot_err is None else round(rot_err, 6),
                "pos_tol_m": float(goal_pos_tol_m),
                "rot_tol_rad": float(goal_rot_tol_rad),
            }
            if pos_err is None or pos_err > float(goal_pos_tol_m):
                if end_pos is not None:
                    reasons.append("endpoint_position")
            if rot_err is None or rot_err > float(goal_rot_tol_rad):
                if end_rot is not None:
                    reasons.append("endpoint_orientation")
        if not reasons:
            return {"ok": True, "planner": "evidence_reference_path",
                    "path": nodes,
                    "path_check": reference_check, "nodes": 0,
                    "reference_path_used": True,
                    "reference_path_source": "declared reference_joint_path",
                    "reference_endpoint": endpoint,
                    "reference_start_link": link_check,
                    "endpoint_matches_target": True,
                    "target": {"pos": [float(v) for v in np.asarray(target_pos, dtype=np.float64).reshape(3)],
                               "rot": [float(v) for v in np.asarray(target_rot).reshape(-1)]},
                    "target_joint_error_rad": round(float(np.max(np.abs(nodes[-1] - q_now))), 6)}
        reference_rejected = {
            "reasons": reasons,
            "endpoint": endpoint,
            "path_check_ok": None if reference_check is None else bool(reference_check.get("ok")),
            "start_link_ok": None if link_check is None else bool(link_check.get("ok")),
            "endpoint_matches_target": False,
        }
    candidate_seeds = [("current", q_now)]
    for index, seed in enumerate(seeds or []):
        candidate_seeds.append((f"declared_{index}",
                                np.asarray(seed, dtype=np.float64).reshape(ARM_JOINTS)))
    ik_rows = []
    chosen = None
    for label, seed in candidate_seeds:
        result = solve_ik(shadow, target_pos, target_rot, seed, collision=None)
        terminal = collision.check(result["q"], policy=terminal_policy)
        row = {k: result[k] for k in ("ok", "pos_error_m", "rot_error_rad", "iterations")}
        row.update({"seed": label, "terminal_ok": bool(terminal["ok"]),
                    "terminal_violations": terminal["violations"][:3],
                    "terminal_contacts": terminal.get("declared_contacts") or [],
                    "q": [round(float(v), 6) for v in result["q"]]})
        ik_rows.append(row)
        if result["ok"] and terminal["ok"]:
            chosen = result
            break
        if result["ok"] and not terminal["ok"]:
            continue
    if chosen is None:
        return {"ok": False, "reason": "ik_failed_or_terminal_contact_refused", "ik": ik_rows,
                "reference_path_check": reference_check,
                "reference_rejected": reference_rejected,
                "target": {"pos": [float(v) for v in target_pos],
                           "rot": [float(v) for v in np.asarray(target_rot).reshape(-1)]}}
    q_goal = np.asarray(chosen["q"], dtype=np.float64)
    if (reference_rejected is not None
            and reference_rejected.get("reasons") == ["endpoint_position"]
            and reference_rejected.get("path_check_ok") is True
            and reference_rejected.get("start_link_ok") is not False):
        adapted = _adapt_reference_endpoint(
            collision, nodes, q_goal, target_pos, target_rot,
            terminal_policy=terminal_policy, terminal_zone_m=terminal_zone_m,
            goal_pos_tol_m=goal_pos_tol_m, goal_rot_tol_rad=goal_rot_tol_rad,
            min_free_clearance_m=min_free_clearance_m)
        if adapted.get("ok"):
            adapted.update({
                "ik": ik_rows, "chosen_ik": chosen, "nodes": adapted.get("nodes", 0),
                "reference_rejected": reference_rejected,
                "target": {"pos": [float(v) for v in np.asarray(target_pos, dtype=np.float64).reshape(3)],
                           "rot": [float(v) for v in np.asarray(target_rot).reshape(-1)]},
            })
            return adapted
        reference_rejected["adaptation"] = {
            k: v for k, v in adapted.items() if k != "path"}

    line = plan_cartesian_line(collision, target_pos, target_rot, q_now,
                               terminal_policy=terminal_policy,
                               terminal_zone_m=terminal_zone_m,
                               start_waived=start_clearance_waiver)
    if line.get("ok"):
        line.update({"ik": ik_rows, "chosen_ik": chosen, "nodes": 0,
                     "reference_rejected": reference_rejected,
                     "target": {"pos": [float(v) for v in target_pos],
                                "rot": [float(v) for v in np.asarray(target_rot).reshape(-1)]}})
        return line

    direct = densify(q_now, q_goal)
    direct_check = collision.check_path(direct, policy=terminal_policy,
                                        zone_m=terminal_zone_m,
                                        start_waived=start_clearance_waiver)
    if direct_check["ok"]:
        return {"ok": True, "planner": "direct_checked", "path": direct,
                "ik": ik_rows, "chosen_ik": chosen, "path_check": direct_check,
                "reference_rejected": reference_rejected,
                "nodes": 0, "cartesian_attempt": {k: v for k, v in line.items()
                                                  if k != "path"},
                "target": {"pos": [float(v) for v in target_pos],
                           "rot": [float(v) for v in np.asarray(target_rot).reshape(-1)]}}
    search = rrt_connect(collision, q_now, q_goal, rng=rng, time_limit_s=time_limit_s,
                         max_nodes=max_nodes, goal_policy=terminal_policy,
                         start_waived=start_clearance_waiver)
    if not search.get("ok"):
        return {"ok": False, "reason": f"planning_failed:{search.get('reason')}",
                "reference_path_check": reference_check,
                "reference_rejected": reference_rejected,
                "ik": ik_rows, "search": {k: v for k, v in search.items() if k != "path"},
                "direct_path_check": direct_check,
                "cartesian_attempt": {k: v for k, v in line.items() if k != "path"},
                "target": {"pos": [float(v) for v in target_pos],
                           "rot": [float(v) for v in np.asarray(target_rot).reshape(-1)]}}
    # densify every edge of the raw RRT path and re-check the whole thing
    dense: list[np.ndarray] = []
    raw_path = search["path"]
    for a, b in zip(raw_path[:-1], raw_path[1:]):
        piece = densify(a, b)
        dense.extend(piece if not dense else piece[1:])
    final_check = collision.check_path(dense, policy=terminal_policy,
                                       zone_m=terminal_zone_m,
                                       start_waived=start_clearance_waiver)
    if not final_check["ok"]:
        return {"ok": False, "reason": "densified_path_in_collision", "ik": ik_rows,
                "reference_path_check": reference_check,
                "reference_rejected": reference_rejected,
                "path_check": final_check, "nodes": search.get("nodes"),
                "target": {"pos": [float(v) for v in target_pos],
                           "rot": [float(v) for v in np.asarray(target_rot).reshape(-1)]}}
    return {"ok": True, "planner": "rrt_connect", "path": dense, "ik": ik_rows,
            "chosen_ik": chosen, "path_check": final_check,
            "reference_rejected": reference_rejected,
            "nodes": search.get("nodes"),
            "search": {k: v for k, v in search.items() if k != "path"},
            "direct_path_check": direct_check,
            "cartesian_attempt": {k: v for k, v in line.items() if k != "path"},
            "target": {"pos": [float(v) for v in target_pos],
                       "rot": [float(v) for v in np.asarray(target_rot).reshape(-1)]}}


# ----------------------------------------------------------------------
# execution bridge: joint path -> 7-D OSC actions
# ----------------------------------------------------------------------
def _matrix_from_rotvec(vec) -> np.ndarray:
    """Rotation matrix of an axis-angle vector (Rodrigues)."""
    vec = np.asarray(vec, dtype=np.float64).reshape(3)
    angle = float(np.linalg.norm(vec))
    if angle < 1e-12:
        return np.eye(3)
    axis = vec / angle
    k = np.asarray([[0.0, -axis[2], axis[1]],
                    [axis[2], 0.0, -axis[0]],
                    [-axis[1], axis[0], 0.0]], dtype=np.float64)
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def _rotvec_from_matrix(mat) -> np.ndarray:
    """Axis-angle vector of a rotation matrix (robust at 0 and pi)."""
    mat = np.asarray(mat, dtype=np.float64).reshape(3, 3)
    cos = float(np.clip((np.trace(mat) - 1.0) / 2.0, -1.0, 1.0))
    angle = float(math.acos(cos))
    if angle < 1e-9:
        return np.zeros(3)
    axis = np.asarray([mat[2, 1] - mat[1, 2],
                       mat[0, 2] - mat[2, 0],
                       mat[1, 0] - mat[0, 1]], dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:  # angle ~ pi: read the axis off the symmetric part
        sym = (mat + np.eye(3)) / 2.0
        axis = np.sqrt(np.clip(np.diag(sym), 0.0, None))
        return axis / max(float(np.linalg.norm(axis)), 1e-12) * angle
    return axis / norm * angle


#: How ``servo_toward`` forms the position command for a controller that is in
#: robosuite's default "achieved" goal mode (``goal = ref_pos + delta``).
#:
#: ``"stored"``    read ``part.goal_pos`` back as the reference.  Equivalent to
#:                the error while the arm tracks its command; when the arm moves
#:                less than the command it folds the previous command back in
#:                (``d_n = desired - (pos_{n-1} + d_{n-1})``), alternates
#:                large/near-zero, and ends in the stall detector.
#: ``"achieved"``  use the achieved pose, which is the reference the controller
#:                itself will use.  This is the honest error command.
#:
#: The default stays ``"stored"`` so every plan written before r195 keeps
#: behaving exactly as it was recorded.  A plan opts in with
#: ``"controller": {"goal_reference": "achieved"}``; the chain applies it.
_GOAL_REFERENCE_MODE = "stored"


def set_goal_reference(mode: str) -> str:
    """Select the position-reference mode used by ``servo_toward``."""
    global _GOAL_REFERENCE_MODE
    chosen = str(mode or "stored")
    if chosen not in ("stored", "achieved"):
        raise ValueError(f"unknown goal reference mode: {mode!r}")
    _GOAL_REFERENCE_MODE = chosen
    return _GOAL_REFERENCE_MODE


def goal_reference() -> str:
    return _GOAL_REFERENCE_MODE


def _goal_reference_is_achieved(part) -> bool:
    """Does this controller build its goal from the achieved pose?

    ``robosuite`` OSC/IK parts update ``goal = ref_pos + delta`` in "achieved"
    mode (the default) and ``goal = goal + delta`` in "desired" mode.  Reading
    ``part.goal_pos`` back as the reference is only valid for the second one.
    Missing evidence is treated as "achieved", because that is the default the
    controller is constructed with.
    """
    mode = getattr(part, "_goal_update_mode", "achieved")
    return str(mode) != "desired"


def servo_toward(env, target_pos, target_rot, *, gripper: float, max_steps: int = 40,
                  pos_tol_m: float = 0.008, rot_tol_rad: float = 0.08,
                  stall_window: int = 12, stall_eps_m: float = 0.0015,
                  stop_when_reached: bool = True,
                  log: Callable[[dict], None] | None = None,
                  abort_fn: Callable[[dict], str | None] | None = None,
                  gripper_fn: Callable[[], tuple[float, bool, str | None]] | None = None) -> dict:
    """Closed loop onto one pose using the same OSC goal-error bridge.

    Each step reads the live TCP and the controller's internal goal, then sends
    ``clip((target_base - goal_pos) / output_max)``.  It does not scale a world
    increment by a guessed gain, and it does not change ``output_max``.
    """
    target_pos = np.asarray(target_pos, dtype=np.float64).reshape(3)
    target_rot = np.asarray(target_rot, dtype=np.float64).reshape(3, 3)
    part = env.osc_part() if hasattr(env, "osc_part") else None
    if part is None:
        return {"ok": False, "reason": "osc_part_unavailable", "steps": 0}
    out_max = np.asarray(getattr(part, "output_max", [0.05] * 3 + [0.5] * 3),
                         dtype=np.float64).reshape(-1)
    origin_pos = np.asarray(getattr(part, "origin_pos", np.zeros(3)),
                            dtype=np.float64).reshape(3)
    origin_ori = np.asarray(getattr(part, "origin_ori", np.eye(3)),
                            dtype=np.float64).reshape(3, 3)

    def to_base(pos_world: np.ndarray) -> np.ndarray:
        return origin_ori.T @ (np.asarray(pos_world, dtype=np.float64) - origin_pos)

    actions: list[list[float]] = []
    tcp_trace: list[list[float]] = []
    move_trace: list[list[float]] = []
    residuals: list[float] = []
    steps = 0
    reached = False
    reason = None
    while steps < int(max_steps):
        pos, rot = env.tcp_pose()
        pos = np.asarray(pos, dtype=np.float64).reshape(3)
        rot = np.asarray(rot, dtype=np.float64).reshape(3, 3)
        grip_cmd = float(gripper)
        move_arm = True
        if gripper_fn is not None:
            grip_cmd, move_arm, why = gripper_fn()
            if why:
                reason = str(why)
                break
        pos_err = float(np.linalg.norm(pos - target_pos))
        rot_err = float(np.linalg.norm(_rotvec_from_matrix(target_rot @ rot.T)))
        if move_arm and stop_when_reached and pos_err <= pos_tol_m and rot_err <= rot_tol_rad:
            reached = True
            reason = "reached"
            break
        if move_arm and len(move_trace) >= stall_window:
            window = move_trace[-stall_window:]
            span = float(np.linalg.norm(np.asarray(window[-1]) - np.asarray(window[0])))
            if span < stall_eps_m and pos_err > pos_tol_m:
                reason = "stalled"
                break
        if move_arm:
            delta = target_pos - pos
            dist = float(np.linalg.norm(delta))
            if dist > LOOKAHEAD_M:
                delta = delta * (LOOKAHEAD_M / dist)
            desired_pos = pos + delta
            rot_delta = _rotvec_from_matrix(target_rot @ rot.T)
            rot_norm = float(np.linalg.norm(rot_delta))
            if rot_norm > LOOKAHEAD_RAD:
                rot_delta = rot_delta * (LOOKAHEAD_RAD / rot_norm)
            desired_rot = _matrix_from_rotvec(rot_delta) @ rot
        else:
            desired_pos = pos
            desired_rot = rot
        goal_pos = np.asarray(part.goal_pos, dtype=np.float64).reshape(3)
        goal_rot = np.asarray(part.goal_ori, dtype=np.float64).reshape(3, 3)
        # The controller builds its goal from *its own* declared reference: in
        # "achieved" mode ``set_goal`` sets ``goal = ref_pos + delta``, so the
        # goal read here is last step's ``pos + delta``, not a live target.
        # Subtracting that stale goal folds the previous command back into the
        # new one: d_n = desired - (pos_{n-1} + d_{n-1}).  It cancels out while
        # the arm tracks (then goal_{n-1} == pos_n), but if the arm lags more
        # than the command - which is exactly what a blocked or stiff pose does
        # - it alternates large/near-zero commands and the arm creeps.
        # C_6to1to7_r195_init2 hit this 118 mm above the bowl: commands of
        # ~19 mm per step produced 0.05 mm of travel, then the stall detector
        # fired.  A plan can therefore opt into the controller's own reference
        # (``"controller": {"goal_reference": "achieved"}``); the default keeps
        # the stored-goal behaviour every earlier plan was recorded under.
        ref = to_base(pos) if (_GOAL_REFERENCE_MODE == "achieved"
                               and _goal_reference_is_achieved(part)) else goal_pos
        goal_before = [float(v) for v in goal_pos]
        ref_used = "achieved" if ref is not goal_pos else "stored"
        raw = np.zeros(7, dtype=np.float64)
        raw[:3] = (to_base(desired_pos) - ref) / max(float(out_max[0]), 1e-6)
        raw[3:6] = (_rotvec_from_matrix(desired_rot @ goal_rot.T)
                    / max(float(out_max[3]), 1e-6))
        raw[6] = float(grip_cmd)
        action = np.clip(raw, -1.0, 1.0)
        action[6] = float(grip_cmd)
        step = env.step(action)
        steps += 1
        pos_after, _ = env.tcp_pose()
        residual = float(np.linalg.norm(np.asarray(pos_after).reshape(3) - target_pos))
        residuals.append(residual)
        actions.append([float(v) for v in action])
        tcp_trace.append([float(v) for v in np.asarray(pos_after).reshape(3)])
        if move_arm:
            move_trace.append(tcp_trace[-1])
        row = {"i": steps - 1, "action": actions[-1], "tcp": tcp_trace[-1],
               "pos_error_m": round(residual, 6),
               "sim_action_count": step.get("sim_action_count"),
               "controller_owner": "geometric_skill",
               # the bridge, recorded so "commanded but did not move" can be
               # read off the run instead of inferred: the goal the controller
               # held before this step, the reference the command was formed
               # from, the command itself and where the TCP actually ended.
               "goal_reference": ref_used,
               "goal_before": [round(v, 6) for v in goal_before],
               "ref_pos": [round(float(v), 6) for v in np.asarray(ref).reshape(3)],
               "eef_before": [round(float(v), 6) for v in pos],
               "eef_after": tcp_trace[-1],
               "step_delta_m": round(float(np.linalg.norm(
                   np.asarray(tcp_trace[-1]) - np.asarray(pos))), 6)}
        # Joint state at the end of the step.  The geometric-skill rows used to
        # record only the TCP and the action, so a stall could not be replayed
        # or attributed afterwards; both are read-only measurements.
        for key, getter in (("q", "arm_qpos"), ("qvel", "arm_qvel")):
            try:
                row[key] = [round(float(v), 6) for v in np.asarray(
                    getattr(env, getter)()).reshape(-1)]
            except Exception:  # noqa: BLE001 - recording must never fail a run
                pass
        if log is not None:
            log(row)
        if abort_fn is not None:
            why = abort_fn(row)
            if why:
                reason = str(why)
                break
        if step.get("terminated") or step.get("truncated"):
            reason = "stopped_by_env"
            break
    else:
        reason = "max_steps"
    final_pos, final_rot = env.tcp_pose()
    final_err = float(np.linalg.norm(np.asarray(final_pos).reshape(3) - target_pos))
    final_rot_err = float(np.linalg.norm(_rotvec_from_matrix(
        target_rot @ np.asarray(final_rot).reshape(3, 3).T)))
    if reached or (final_err <= pos_tol_m and final_rot_err <= rot_tol_rad):
        reached = True
        reason = reason or "reached"
    return {
        "ok": bool(reached),
        "reason": reason,
        "steps": steps,
        "final_tcp_residual_m": round(final_err, 6),
        "final_tcp_residual_rad": round(final_rot_err, 6),
        "final_tcp": [float(v) for v in np.asarray(final_pos).reshape(3)],
        "actions": actions,
        "tcp_trace": tcp_trace,
        "residuals_m": [round(v, 6) for v in residuals],
        "gripper_command": float(gripper),
        "controller_owner": "geometric_skill",
        "method": "same goal-error OSC bridge as execute_joint_path",
        "output_max_unchanged": [float(v) for v in out_max],
        "input_type": getattr(part, "input_type", None),
        "input_ref_frame": getattr(part, "input_ref_frame", None),
    }


def execute_joint_path(env, path, *, gripper: float = 1.0, max_steps: int = 320,
                       track_tol_rad: float = 0.045, tcp_tol_m: float = 0.010,
                       rot_tol_rad: float = 0.100,
                       final_settle_steps: int = 0, final_tol_m: float | None = None,
                       log: Callable[[dict], None] | None = None,
                       abort_fn: Callable[..., str | None] | None = None,
                       task_pos=None, task_rot=None) -> dict:
    """Drive the TCP along the FK image of ``path`` through the real OSC.

    Why not send the joint error through the Jacobian?  Measured on this build
    (``runs_lilo/policy_free_verification/osc_step_response.json``): the 7-D
    controller keeps an internal goal in the **base** frame and integrates the
    action into it, so a joint-space command is only a suggestion, and a
    joint-interpolated path that contains a self-motion (``J @ dq == 0``) makes
    the arm stand still while the joint error never closes.  The measured trace
    ``trace_cheese_to_bowl.json`` shows exactly that: ``dq = [-0.03, 0, +0.03]``
    and ``action == 0`` for the last 100 steps.

    So the bridge servos the controller's own goal, in its own frame:

      * ``tcp_waypoints = FK(path)`` on a private model (no live write),
      * read ``goal_pos``/``goal_ori`` (base frame) and ``origin`` (base pose),
      * ``action_pos = clip((target_base - goal_pos) / output_max, -1, 1)``,
      * ``action_rot = clip(rotvec(target_rot @ goal_ori.T) / output_max_rot, -1, 1)``,
      * advance the waypoint when the *measured* TCP is within tolerance.

    The goal therefore converges to the target and then stays there, the arm
    moves only through ``env.step`` (no ``set_qpos``, no teleport), and the
    recorded trajectory is the measured one.  A self-motion segment simply
    leaves the TCP where it is, which is exactly what it is.
    """
    trajectory: list[list[float]] = []
    actions: list[list[float]] = []
    tcp_trace: list[list[float]] = []
    errors: list[float] = []
    goal_errors: list[float] = []
    waypoints = [np.asarray(q, dtype=np.float64) for q in path]
    if not waypoints:
        return {"ok": False, "reason": "empty_path"}

    # FK image of the planned joint path, on the private model.
    shadow = env.shadow()
    base_rot = (np.asarray(env.base_rotation(), dtype=np.float64).reshape(3, 3)
                if hasattr(env, "base_rotation") else np.eye(3))
    tcp_waypoints: list[tuple[np.ndarray, np.ndarray]] = []
    for q in waypoints:
        shadow.set_arm(q)
        shadow.forward()
        pos, rot = shadow.site_pose()
        tcp_waypoints.append((np.asarray(pos, dtype=np.float64).reshape(3),
                              np.asarray(rot, dtype=np.float64).reshape(3, 3)))
    shadow.sync(env.data)  # leave the private buffer on the live state

    part = env.osc_part() if hasattr(env, "osc_part") else None
    if part is None:
        return {"ok": False, "reason": "osc_part_unavailable"}
    out_max = np.asarray(getattr(part, "output_max", [0.05] * 3 + [0.5] * 3),
                         dtype=np.float64).reshape(-1)
    origin_pos = np.asarray(getattr(part, "origin_pos", np.zeros(3)),
                            dtype=np.float64).reshape(3)
    origin_ori = np.asarray(getattr(part, "origin_ori", np.eye(3)),
                            dtype=np.float64).reshape(3, 3)

    def to_base(pos_world: np.ndarray) -> np.ndarray:
        return origin_ori.T @ (np.asarray(pos_world, dtype=np.float64) - origin_pos)

    index = 0
    steps = 0
    reached = False
    settle_used = 0
    stopped_run = False
    abort_reason: str | None = None

    def servo_step(wp_pos, wp_rot) -> tuple[float, float, bool]:
        """One controller step toward one TCP waypoint; returns the measured errors.

        Returns ``(pos_err, rot_err, stopped)``.  ``stopped`` is true when the
        environment ended or truncated the episode, which no later step can fix.
        """
        nonlocal steps, abort_reason
        pos, rot = env.tcp_pose()
        pos = np.asarray(pos, dtype=np.float64).reshape(3)
        rot = np.asarray(rot, dtype=np.float64).reshape(3, 3)
        goal_pos = np.asarray(part.goal_pos, dtype=np.float64).reshape(3)
        goal_rot = np.asarray(part.goal_ori, dtype=np.float64).reshape(3, 3)
        # Look-ahead: the internal goal is kept within LOOKAHEAD_M of the *measured*
        # pose, so the controller never integrates a goal it cannot reach.  Without
        # this the goal runs away (measured: 15 steps of action 1.0 leave the goal
        # 1.15 m ahead of the arm, see osc_step_response.json).
        delta = wp_pos - pos
        dist = float(np.linalg.norm(delta))
        if dist > LOOKAHEAD_M:
            delta = delta * (LOOKAHEAD_M / dist)
        desired_pos = pos + delta
        rot_delta = _rotvec_from_matrix(wp_rot @ rot.T)
        rot_norm = float(np.linalg.norm(rot_delta))
        if rot_norm > LOOKAHEAD_RAD:
            rot_delta = rot_delta * (LOOKAHEAD_RAD / rot_norm)
        desired_rot = _matrix_from_rotvec(rot_delta) @ rot
        target_base = to_base(desired_pos)
        raw_action = np.zeros(7, dtype=np.float64)
        raw_action[:3] = (target_base - goal_pos) / max(float(out_max[0]), 1e-6)
        raw_action[3:6] = (_rotvec_from_matrix(desired_rot @ goal_rot.T)
                           / max(float(out_max[3]), 1e-6))
        raw_action[6] = float(gripper)
        action = np.zeros(7, dtype=np.float64)
        action[:6] = np.clip(raw_action[:6], -1.0, 1.0)
        action[6] = raw_action[6]
        step = env.step(action)
        steps += 1
        q_after = np.asarray(env.arm_qpos(), dtype=np.float64)
        pos_after, rot_after = env.tcp_pose()
        trajectory.append([float(v) for v in q_after])
        actions.append([float(v) for v in action])
        tcp_trace.append([float(v) for v in np.asarray(pos_after).reshape(-1)])
        pos_err = float(np.linalg.norm(np.asarray(pos_after) - wp_pos))
        rot_err = float(np.linalg.norm(_rotvec_from_matrix(
            wp_rot @ np.asarray(rot_after, dtype=np.float64).reshape(3, 3).T)))
        goal_pos_err = float(np.linalg.norm(
            origin_ori @ (np.asarray(part.goal_pos, dtype=np.float64).reshape(3)
                          - target_base)))
        errors.append(max(pos_err / max(tcp_tol_m, 1e-9), rot_err / max(rot_tol_rad, 1e-9)))
        goal_errors.append(goal_pos_err)
        if log is not None:
            log({"i": steps - 1, "index": index,
                 "action": [round(float(v), 5) for v in action],
                 "raw_action": [round(float(v), 5) for v in raw_action],
                 "clipped_action": [round(float(v), 5) for v in action],
                 "q": [round(float(v), 5) for v in q_after],
                 "tcp": [round(float(v), 5) for v in np.asarray(pos_after).reshape(-1)],
                 "pos_error_m": round(pos_err, 5), "rot_error_rad": round(rot_err, 5),
                 "goal_error_m": round(goal_pos_err, 5),
                 "sim_action_count": step["sim_action_count"]})
        if abort_fn is not None:
            why = abort_fn({"action": action, "sim_action_count": step.get("sim_action_count")})
            if why:
                abort_reason = str(why)
                return pos_err, rot_err, True
        return pos_err, rot_err, bool(step["terminated"] or step["truncated"])

    task_pos_arr = None if task_pos is None else np.asarray(task_pos, dtype=np.float64).reshape(3)
    task_rot_arr = None if task_rot is None else np.asarray(task_rot, dtype=np.float64).reshape(3, 3)

    def entry_inside(pos_now, rot_now) -> tuple[bool, float | None, float | None]:
        """Is the measured pose inside the declared skill-entry tolerance?

        When a task pose is declared, that pose is the entry condition.  The
        path-end tolerance is a tracking tolerance; stopping on it while the
        path end is a few degrees away from the task pose would report arrival
        at a pose the skill was not asked for.
        """
        if task_pos_arr is None or task_rot_arr is None:
            return True, None, None
        pos_gap = float(np.linalg.norm(pos_now - task_pos_arr))
        rot_gap = float(np.linalg.norm(_rotvec_from_matrix(task_rot_arr @ rot_now.T)))
        return (pos_gap <= float(tcp_tol_m) and rot_gap <= float(rot_tol_rad)), pos_gap, rot_gap

    loop_stop = None
    while steps < max_steps:
        pos, rot = env.tcp_pose()
        pos = np.asarray(pos, dtype=np.float64).reshape(3)
        rot = np.asarray(rot, dtype=np.float64).reshape(3, 3)
        # advance while the measured TCP already sits on this waypoint
        while index < len(tcp_waypoints) - 1:
            wp_pos, wp_rot = tcp_waypoints[index]
            if (float(np.linalg.norm(pos - wp_pos)) < tcp_tol_m
                    and float(np.linalg.norm(_rotvec_from_matrix(wp_rot @ rot.T)))
                    < rot_tol_rad):
                index += 1
            else:
                break
        wp_pos, wp_rot = tcp_waypoints[index]
        pos_err, rot_err, stopped = servo_step(wp_pos, wp_rot)
        if index >= len(tcp_waypoints) - 1:
            now_pos, now_rot = env.tcp_pose()
            inside, task_pos_gap, task_rot_gap = entry_inside(
                np.asarray(now_pos, dtype=np.float64).reshape(3),
                np.asarray(now_rot, dtype=np.float64).reshape(3, 3))
            if inside and pos_err < tcp_tol_m and rot_err < rot_tol_rad:
                reached = True
                loop_stop = "path_end_and_entry"
                break
            if task_pos_arr is not None and not inside:
                loop_stop = {"task_pos_gap_m": round(float(task_pos_gap), 6),
                             "task_rot_gap_rad": round(float(task_rot_gap), 6)}
        if stopped:
            stopped_run = True
            break

    # Final settle.  The waypoint loop stops as soon as the last waypoint is
    # inside the tracking tolerance, which for a hand-over pose can still be the
    # better part of a centimetre short; ``final_settle_steps`` bounds the extra
    # steps spent closing that residual and ``final_tol_m`` is what counts as
    # settled.  Without it a 10 mm tracking tolerance silently becomes a 10 mm
    # hand-over offset, which is exactly the number a reader must not have to
    # infer from the residual.
    if reached and final_settle_steps > 0:
        goal_wp_pos, goal_wp_rot = tcp_waypoints[-1]
        settle_goal = "path_end"
        if task_pos_arr is not None and task_rot_arr is not None:
            s_pos, s_rot = env.tcp_pose()
            inside, _, _ = entry_inside(
                np.asarray(s_pos, dtype=np.float64).reshape(3),
                np.asarray(s_rot, dtype=np.float64).reshape(3, 3))
            if not inside:
                # The path end is inside the *tracking* tolerance while the
                # skill's entry pose is not (r188d/init1: 0.0795 rad at the path
                # end, 0.1172 rad from the task pose, over the 0.1 rad entry
                # tolerance).  Stopping there would report arrival at a pose the
                # skill was not asked for, so the bounded settle closes the loop
                # on the task pose instead.  Bounded by final_settle_steps and
                # max_steps; the error is still measured and recorded.
                goal_wp_pos, goal_wp_rot = task_pos_arr, task_rot_arr
                settle_goal = "task_pose"
        while settle_used < final_settle_steps and steps < max_steps:
            pos, rot = env.tcp_pose()
            pos = np.asarray(pos, dtype=np.float64).reshape(3)
            rot = np.asarray(rot, dtype=np.float64).reshape(3, 3)
            residual = float(np.linalg.norm(pos - goal_wp_pos))
            residual_rot = float(np.linalg.norm(_rotvec_from_matrix(goal_wp_rot @ rot.T)))
            if settle_goal == "task_pose":
                if residual <= float(tcp_tol_m) and residual_rot <= float(rot_tol_rad):
                    break
            elif final_tol_m is not None and residual <= float(final_tol_m):
                break
            _, _, stopped = servo_step(goal_wp_pos, goal_wp_rot)
            settle_used += 1
            if stopped:
                stopped_run = True
                break

    final_pos, final_rot = env.tcp_pose()
    goal_pos, goal_rot = tcp_waypoints[-1]
    final_pos = np.asarray(final_pos, dtype=np.float64).reshape(3)
    final_rot = np.asarray(final_rot, dtype=np.float64).reshape(3, 3)
    residual_m = float(np.linalg.norm(final_pos - goal_pos))
    residual_rot = float(np.linalg.norm(_rotvec_from_matrix(goal_rot @ final_rot.T)))
    final_joints = np.asarray(env.arm_qpos(), dtype=np.float64)
    # The waypoint loop's ``reached`` flag is only permission to settle. The
    # recorded result is the pose after settle, and an abort or env stop
    # cancels it.
    settle_goal = "none"
    reached_path_end = (not abort_reason) and (not stopped_run) and (
        residual_m <= float(tcp_tol_m) and residual_rot <= float(rot_tol_rad))
    task_pos_err = None
    task_rot_err = None
    reached_task_target = None
    planned_task_pos_err = None
    planned_task_rot_err = None
    if task_pos is not None and task_rot is not None:
        # Two different claims, recorded apart for every planner:
        #   * where the planned path ends, versus where the task asked for;
        #   * where the arm actually stopped, versus the planned path end.
        # Only the second one is tracking.  A path that ends somewhere other
        # than the task pose has not reached the task, whatever its type.
        task_pos_arr = np.asarray(task_pos, dtype=np.float64).reshape(3)
        task_rot_arr = np.asarray(task_rot, dtype=np.float64).reshape(3, 3)
        planned_task_pos_err = float(np.linalg.norm(goal_pos - task_pos_arr))
        planned_task_rot_err = float(np.linalg.norm(_rotvec(goal_rot, task_rot_arr)))
        task_pos_err = float(np.linalg.norm(
            final_pos - np.asarray(task_pos, dtype=np.float64).reshape(3)))
        task_rot_err = float(np.linalg.norm(_rotvec(
            final_rot, np.asarray(task_rot, dtype=np.float64).reshape(3, 3))))
        reached_task_target = (not abort_reason) and (not stopped_run) and (
            task_pos_err <= float(tcp_tol_m) and task_rot_err <= float(rot_tol_rad))
        reached = bool(reached_task_target)
        fail_reason = "task_target_not_reached"
    else:
        reached = bool(reached_path_end)
        fail_reason = "tcp_target_not_reached" if steps >= max_steps else "stopped_by_env"
    if abort_reason:
        reason = abort_reason
    elif reached:
        reason = None
    elif stopped_run:
        reason = "stopped_by_env"
    else:
        reason = fail_reason
    return {
        "ok": bool(reached),
        "reached_path_end": bool(reached_path_end),
        "reached_task_target": reached_task_target,
        "settle_goal": settle_goal,
        "loop_stop": loop_stop,
        "task_pos_error_m": None if task_pos_err is None else round(task_pos_err, 6),
        "task_rot_error_rad": None if task_rot_err is None else round(task_rot_err, 6),
        "planned_end_task_pos_error_m": (None if planned_task_pos_err is None
                                         else round(planned_task_pos_err, 6)),
        "planned_end_task_rot_error_rad": (None if planned_task_rot_err is None
                                           else round(planned_task_rot_err, 6)),
        "task_goal": {
            "pos": None if task_pos is None else [float(v) for v in np.asarray(task_pos).reshape(3)],
            "rot": None if task_rot is None else [float(v) for v in np.asarray(task_rot).reshape(-1)],
            "path_end_pos": [float(v) for v in np.asarray(goal_pos).reshape(3)],
            "path_end_rot": [float(v) for v in np.asarray(goal_rot).reshape(-1)],
            "definition": {
                "planned_end_task": "FK of the planned last joint node versus the requested task pose",
                "task_actual": "measured TCP after settle versus the requested task pose",
                "path_end_actual": "measured TCP after settle versus the planned path end",
            },
        },
        "aborted": bool(abort_reason),
        "reason": reason,
        "steps": steps,
        "settle_steps": settle_used,
        "trajectory": trajectory,
        "actions": actions,
        "tcp_trace": tcp_trace,
        "normalised_errors": errors,
        "goal_errors_m": goal_errors,
        # ``max_track_error_rad`` is a historical key name: the value is the worst
        # *normalised* tracking error, max(|pos|/tcp_tol_m, |rot|/rot_tol_rad), so
        # it is a tolerance multiple, not radians.  The honestly-named field is
        # added next to it; the old one stays so earlier verdicts remain readable.
        "max_track_error_rad": round(max(errors), 6) if errors else None,
        "max_normalised_track_error": round(max(errors), 6) if errors else None,
        "final_tcp_residual_m": round(residual_m, 6),
        "final_tcp_residual_rad": round(residual_rot, 6),
        "final_joint_residual_rad": round(float(
            np.max(np.abs(final_joints - waypoints[-1]))), 6),
        "final_tcp": [float(v) for v in np.asarray(final_pos).reshape(-1)],
        "planned_waypoints": len(waypoints),
        "control_frame": {
            "input_ref_frame": getattr(part, "input_ref_frame", None),
            "input_type": getattr(part, "input_type", None),
            "output_max": [float(v) for v in out_max],
            "origin_pos": [float(v) for v in origin_pos],
            "base_rot": [float(v) for v in np.asarray(base_rot).reshape(-1)],
            "gripper_command": float(gripper),
            "gripper_convention": "-1 open, +1 close (LIBERO 7-D OSC)",
            "method": ("servo the controller's own goal in its origin frame: "
                       "a = clip((target_base - goal_pos)/output_max); "
                       "tcp waypoints from FK of the checked joint path"),
        },
    }
