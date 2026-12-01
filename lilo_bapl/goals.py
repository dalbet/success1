"""LIBERO goal atoms and payload readiness, copied from LIBERO's own code.

Every atom here reproduces a specific function in the installed LIBERO tree,
because a goal that is "close enough" is a different goal:

* ``(On <obj> <obj>)``      -> ``ObjectState.check_ontop``
  (``envs/object_states/base_object_states.py``).  It is **not** a bounding-box
  test: it needs ``lower.z <= upper.z``, a *physical contact* between the two
  bodies' ``contact_geoms``, and centres closer than 3 cm in xy.
* ``(On <obj> <site>)``     -> ``SiteObjectState.check_ontop`` ->
  ``SiteObject.under`` (``envs/objects/site_object.py``) plus, when the site has
  a parent, ``check_contact(parent, obj)``.
* ``(Turnon <fixture>)``    -> ``FlatStove.turn_on``
  (``envs/objects/articulated_objects.py``): the knob joint's qpos is at least
  the low end of ``default_turnon_ranges`` (0.5 for the flat stove).

Contacts are read with the same rule robosuite uses: a contact counts when one
geom name is in one object's ``contact_geoms`` and the other geom name is in the
other object's.

The env's own ``_check_success()`` is evaluated on every step *in addition* to
the atoms; for the stage whose BDDL the env was built from it must agree, and a
disagreement is reported as a contract anomaly rather than averaged away.

Payload readiness is deliberately **not** a LIBERO predicate: it is a separate,
pre-declared measurement, and it can never change a native verdict.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

TURNON_MIN_QPOS = 0.5          # FlatStove.default_turnon_ranges = [0.5, 2.1]
ON_XY_TOL_M = 0.030            # ObjectState.check_ontop: norm(xy) < 0.03
UNDER_FLOOR_M = 0.005          # SiteObject.under: size_z - 0.005
UNDER_CEILING_M = 0.10         # SiteObject.under: size_z + other_height(0.10)


# ----------------------------------------------------------------------
# scene helpers (oracle reads)
# ----------------------------------------------------------------------
def _domain(env):
    """The BDDL domain that owns ``objects_dict`` / ``object_sites_dict``.

    ``env`` here is the lab's ``InProcessLiberoEnv``; its ``.env`` is the
    ``OffScreenRenderEnv`` gym wrapper, whose ``.env`` is the robosuite/LIBERO
    domain.  LIBERO puts ``get_object``/``objects_dict``/``object_sites_dict``
    on that innermost object, so walk down until they are found instead of
    guessing a fixed number of hops.
    """
    node = getattr(env, "env", None)
    for _ in range(5):
        if node is None:
            break
        if hasattr(node, "objects_dict") or hasattr(node, "get_object"):
            if hasattr(node, "objects_dict") or hasattr(node, "object_sites_dict"):
                return node
        node = getattr(node, "env", None)
    return getattr(env, "env", env)


def object_body_name(env, name: str) -> str | None:
    """LIBERO reads ``body_xpos[obj_body_id[name]]``; that id is ``<name>_main``."""
    model = env.model
    for candidate in (f"{name}_main", name):
        try:
            if int(model.body_name2id(candidate)) >= 0:
                return candidate
        except Exception:  # noqa: BLE001
            continue
    return None


def body_pos(env, name: str) -> np.ndarray | None:
    body = object_body_name(env, name)
    if body is None:
        return None
    body_id = int(env.model.body_name2id(body))
    return np.asarray(env.data.body_xpos[body_id], dtype=np.float64).reshape(3).copy()


def body_quat(env, name: str) -> np.ndarray | None:
    body = object_body_name(env, name)
    if body is None:
        return None
    body_id = int(env.model.body_name2id(body))
    return np.asarray(env.data.body_xquat[body_id], dtype=np.float64).reshape(4).copy()


def _model_object(env, name: str):
    domain = _domain(env)
    getter = getattr(domain, "get_object", None)
    if callable(getter):
        try:
            obj = getter(name)
            if obj is not None:
                return obj
        except Exception:  # noqa: BLE001
            pass
    for attr in ("objects_dict", "fixtures_dict"):
        table = getattr(domain, attr, None) or {}
        if name in table:
            return table[name]
    return None


def contact_geoms(env, name: str) -> list[str]:
    """Declared contact geoms, falling back to the body's own geoms."""
    obj = _model_object(env, name)
    geoms = getattr(obj, "contact_geoms", None)
    if geoms:
        return [str(g) for g in geoms]
    body = object_body_name(env, name)
    if body is None:
        return []
    model = env.model
    out = []
    body_id = int(model.body_name2id(body))
    for geom_id in range(int(model.ngeom)):
        if int(model.geom_bodyid[geom_id]) != body_id:
            continue
        if int(model.geom_contype[geom_id]) == 0 and int(model.geom_conaffinity[geom_id]) == 0:
            continue
        gname = model.geom_id2name(geom_id)
        if gname:
            out.append(str(gname))
    return out


def check_contact(env, a: str, b: str | None = None) -> dict:
    """robosuite ``check_contact`` on the two objects' declared contact geoms.

    ``contact`` is ``None`` when either side has no contact geoms at all: that is
    missing evidence, not a negative and not a positive.
    """
    ga = set(contact_geoms(env, a))
    gb = None if b is None else set(contact_geoms(env, b))
    if not ga or (gb is not None and not gb):
        return {"contact": None, "available": False, "hits": [],
                "geoms_a": sorted(ga), "geoms_b": None if gb is None else sorted(gb),
                "reason": "no_contact_geoms_for_" + ("a" if not ga else "b")}
    model, data = env.model, env.data
    hits = []
    for index in range(int(data.ncon)):
        contact = data.contact[index]
        n1 = model.geom_id2name(int(contact.geom1)) or ""
        n2 = model.geom_id2name(int(contact.geom2)) or ""
        if (n1 in ga and (gb is None or n2 in gb)) or (n2 in ga and (gb is None or n1 in gb)):
            hits.append({"geoms": [n1, n2], "dist": round(float(contact.dist), 6)})
            if len(hits) >= 3:
                break
    return {"contact": bool(hits), "available": True, "hits": hits,
            "geoms_a": sorted(ga), "geoms_b": None if gb is None else sorted(gb)}


# ----------------------------------------------------------------------
# atoms
# ----------------------------------------------------------------------
def on_object_object(env, upper: str, lower: str) -> dict:
    """``On upper lower`` exactly as ``ObjectState.check_ontop`` computes it."""
    upper_pos = body_pos(env, upper)
    lower_pos = body_pos(env, lower)
    if upper_pos is None or lower_pos is None:
        return {"available": False, "reason": "body_position_missing",
                "upper": upper, "lower": lower}
    contact = check_contact(env, lower, upper)
    xy = float(np.linalg.norm(lower_pos[:2] - upper_pos[:2]))
    z_ok = bool(lower_pos[2] <= upper_pos[2])
    if contact["contact"] is None:
        return {"available": False, "reason": contact.get("reason", "contact_unreadable"),
                "upper": upper, "lower": lower,
                "contact_geoms": [contact.get("geoms_a"), contact.get("geoms_b")]}
    passed = bool(z_ok and contact["contact"] and xy < ON_XY_TOL_M)
    return {
        "available": True,
        "predicate": "On",
        "kind": "object_object",
        "upper": upper,
        "lower": lower,
        "upper_pos": [float(v) for v in upper_pos],
        "lower_pos": [float(v) for v in lower_pos],
        "z_order_ok": z_ok,
        "xy_distance_m": round(xy, 6),
        "xy_tolerance_m": ON_XY_TOL_M,
        "contact": contact["contact"],
        "contact_hits": contact["hits"],
        "passed": passed,
        "source": "ObjectState.check_ontop (z order + physical contact + xy < 0.03)",
    }


def site_geometry(env, site: str) -> dict | None:
    model = env.model
    try:
        site_id = int(model.site_name2id(site))
    except Exception:  # noqa: BLE001
        return None
    if site_id < 0:
        return None
    return {
        "id": site_id,
        "pos": np.asarray(env.data.site_xpos[site_id], dtype=np.float64).reshape(3).copy(),
        "mat": np.asarray(env.data.site_xmat[site_id], dtype=np.float64).reshape(3, 3).copy(),
        "size": np.asarray(model.site_size[site_id], dtype=np.float64).reshape(-1)[:3].copy(),
        "body": model.body_id2name(int(model.site_bodyid[site_id])),
    }


def site_parent(env, site: str) -> str | None:
    """``SiteObject.parent_name`` from the live site table (never guessed)."""
    obj = site_object(env, site)
    return None if obj is None else getattr(obj, "parent_name", None)


def site_object(env, site: str):
    sites = getattr(_domain(env), "object_sites_dict", None) or {}
    return sites.get(site)


def on_site_under(env, obj: str, site: str, *, parent: str | None = None) -> dict:
    """``On obj site`` exactly as ``SiteObject.under`` computes it."""
    geo = site_geometry(env, site)
    pos = body_pos(env, obj)
    if geo is None or pos is None:
        return {"available": False, "reason": "site_or_body_missing", "object": obj, "site": site}
    site_pos = np.asarray(geo["pos"], dtype=np.float64)
    model_size = np.asarray(geo["size"], dtype=np.float64)
    declared = site_object(env, site)
    # LIBERO reads ``this_object.size`` from the BDDL SiteObject, not from the
    # MuJoCo site.  Use the declared one when present and keep both in evidence.
    size, size_source = model_size, "mujoco_site_size"
    if declared is not None and getattr(declared, "size", None) is not None:
        try:
            size = np.asarray(declared.size, dtype=np.float64).reshape(-1)[:3]
            size_source = "libero_site_object"
        except Exception:  # noqa: BLE001 - keep the model size, and say which was used
            size, size_source = model_size, "mujoco_site_size"
    delta = np.asarray(geo["mat"], dtype=np.float64) @ (pos - site_pos)
    in_height = bool(size[2] - UNDER_FLOOR_M < delta[2] < size[2] + UNDER_CEILING_M)
    in_xy = bool(np.all(np.abs(delta[:2]) < size[:2]))
    under = bool(in_height and in_xy)
    parent_contact = None
    parent_name = parent if parent is not None else site_parent(env, site)
    if parent_name:
        # SiteObjectState.check_ontop also requires contact with the parent fixture
        reading = check_contact(env, str(parent_name), obj)
        parent_contact = reading["contact"]
        if parent_contact is None:
            return {"available": False, "reason": "parent_contact_unreadable",
                    "object": obj, "site": site, "parent": str(parent_name),
                    "contact_geoms": [reading.get("geoms_a"), reading.get("geoms_b")],
                    "under": under, "local_delta": [float(v) for v in delta]}
    passed = bool(under and parent_contact is not False)
    return {
        "available": True,
        "predicate": "On",
        "kind": "object_site",
        "object": obj,
        "site": site,
        "object_pos": [float(v) for v in pos],
        "site_pos": [float(v) for v in site_pos],
        "site_size": [float(v) for v in size],
        "mujoco_site_size": [float(v) for v in model_size],
        "size_source": size_source,
        "local_delta": [float(v) for v in delta],
        "height_ok": in_height,
        "xy_ok": in_xy,
        "under": under,
        "parent": parent_name,
        "parent_contact": parent_contact,
        "passed": passed,
        "source": ("SiteObject.under (size_z-0.005 < dz < size_z+0.10, |dxy| < size_xy)"
                   " + parent contact when the site has a parent"),
    }


def turnon(env, fixture: str, *, joint: str = "flat_stove_1_button") -> dict:
    """``Turnon fixture`` exactly as ``FlatStove.turn_on`` computes it."""
    value = env.joint_position(joint)
    if value is None:
        return {"available": False, "reason": f"joint {joint!r} not in the model",
                "fixture": fixture}
    return {
        "available": True,
        "predicate": "Turnon",
        "kind": "fixture_joint",
        "fixture": fixture,
        "joint": joint,
        "joint_qpos": round(float(value), 6),
        "threshold": TURNON_MIN_QPOS,
        "passed": bool(float(value) >= TURNON_MIN_QPOS),
        "source": "FlatStove.turn_on: qpos >= min(default_turnon_ranges) = 0.5",
    }


def evaluate_atom(env, atom: dict) -> dict:
    kind = str(atom.get("kind") or "")
    aid = str(atom.get("id") or kind)
    if kind == "object_object":
        reading = on_object_object(env, str(atom["upper"]), str(atom["lower"]))
    elif kind == "object_site":
        reading = on_site_under(env, str(atom["object"]), str(atom["site"]),
                                parent=atom.get("parent"))
    elif kind == "fixture_joint":
        reading = turnon(env, str(atom["fixture"]), joint=str(atom.get("joint", "flat_stove_1_button")))
    elif kind == "native":
        value = bool(env.native_latch)
        reading = {"available": True, "passed": value, "native": value,
                   "source": "env._check_success() latch of the built BDDL"}
    else:
        reading = {"available": False, "reason": f"unknown atom kind {kind!r}"}
    out = {"id": aid, "atom": {k: atom.get(k) for k in ("kind", "upper", "lower", "object",
                                                       "site", "fixture", "joint")},
           **reading}
    out["status"] = str(atom.get("status") or "native")
    out["verdict"] = ("unavailable" if not reading.get("available")
                      else ("passed" if reading.get("passed") else "failed"))
    return out


COMPOSITE_PROTOCOL = "composite_conjunction_v1"


def eval_composite(env, atoms: list[dict], *, scene_latch_covers: list[str]) -> dict:
    """Final conjunction of explicit atoms.  The scene latch is reported, not required.

    A latch proves only the BDDL this env was built from.  A task-6 scene latch
    covers cheese-on-bowl and cannot certify bowl-on-stove or the knob.  A
    missing or unknown predicate stays unknown and is not a pass.
    """
    rows = [evaluate_atom(env, atom) for atom in atoms]
    flags = []
    for row in rows:
        if not row.get("available") or row.get("passed") is None:
            flags.append(None)
        else:
            flags.append(bool(row.get("passed")))
    if any(flag is None for flag in flags):
        conjunction = None
    else:
        conjunction = all(flags)
    latch = bool(getattr(env, "native_latch", False))
    covers = [str(item) for item in scene_latch_covers]
    atom_ids = [str(row.get("id")) for row in rows]
    covers_composite = bool(atom_ids) and set(atom_ids) <= set(covers)
    return {
        "protocol": COMPOSITE_PROTOCOL,
        "final_conjunction": {
            "passed": conjunction,
            "atoms": rows,
            "rule": "all explicit atoms true on this one final state; a missing predicate is not a pass",
        },
        "scene_native_latch": {
            "latched": latch,
            "covers": covers,
            "covers_composite": covers_composite,
            "required_for_composite": False,
            "note": ("the latch is only evidence for the predicates it covers; "
                     "it is not asked to prove a conjunction outside that coverage"),
        },
        "passed": conjunction is True,
    }


def eval_joint_atoms(env, atoms: list[dict], *, native_atom: dict | None = None) -> dict:
    """The corrected final conjunction.

    The round-5 ``skill.eval_joint`` evaluated every atom with ``baseline={}`` and
    ``native=None``, so a ``native`` atom was always "unavailable" and a
    displacement atom always lost its baseline.  This version evaluates each
    atom against the live env, keeps the env's own latch *only* for the atom the
    built BDDL actually certifies, and never folds ``unavailable`` into a pass.
    """
    rows = [evaluate_atom(env, atom) for atom in atoms]
    flags = [row.get("passed") for row in rows]
    atoms_now = None if any(flag is None for flag in flags) else all(bool(f) for f in flags)
    latch = bool(env.native_latch)
    native_applicable = native_atom is not None
    anomaly = None
    if atoms_now is None:
        anomaly = "atom_evidence_unavailable"
    elif native_applicable and atoms_now and not latch:
        anomaly = "latch_missing_while_atoms_hold"
    elif native_applicable and latch and not atoms_now:
        anomaly = "momentary_success_not_sustained"
    passed = bool(atoms_now) and (latch if native_applicable else True)
    return {
        "id": "joint",
        "atoms": rows,
        "atoms_now": atoms_now,
        "native_latched": latch,
        "native_applicable": native_applicable,
        "native_atom_id": None if native_atom is None else native_atom.get("id"),
        "agreement": anomaly is None,
        "anomaly": anomaly,
        "passed": passed,
        "verdict": ("unavailable" if atoms_now is None else ("passed" if passed else "failed")),
        "note": ("every declared atom holds now"
                 + (" and LIBERO latched the BDDL this env was built from"
                    if native_applicable else
                    "; the env's latch certifies a different BDDL, so it is recorded but not required")),
    }


# ----------------------------------------------------------------------
# payload readiness (a declared measurement, never a native predicate)
# ----------------------------------------------------------------------
def world_aabb(env, name: str) -> dict | None:
    """World-space AABB of one body's collision geoms (for 'inside the bowl')."""
    model, data = env.model, env.data
    body_name = object_body_name(env, name)
    if body_name is None:
        return None
    body_id = int(model.body_name2id(body_name))
    lows, highs = [], []
    for geom_id in range(int(model.ngeom)):
        if int(model.geom_bodyid[geom_id]) != body_id:
            continue
        if int(model.geom_contype[geom_id]) == 0 and int(model.geom_conaffinity[geom_id]) == 0:
            continue
        aabb = np.asarray(model.geom_aabb[geom_id], dtype=np.float64).reshape(2, 3)
        rot = np.asarray(data.geom_xmat[geom_id], dtype=np.float64).reshape(3, 3)
        centre = np.asarray(data.geom_xpos[geom_id], dtype=np.float64).reshape(3)
        # rotate the 8 local corners and take their extent
        corners = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    local = np.asarray([aabb[1, 0] * sx, aabb[1, 1] * sy, aabb[1, 2] * sz])
                    corners.append(centre + rot @ local)
        corners = np.asarray(corners)
        lows.append(corners.min(axis=0))
        highs.append(corners.max(axis=0))
    if not lows:
        return None
    low = np.min(np.asarray(lows), axis=0)
    high = np.max(np.asarray(highs), axis=0)
    return {"low": [float(v) for v in low], "high": [float(v) for v in high],
            "body": body_name, "n_geoms": len(lows)}


def free_joint_velocity(env, name: str) -> list[float] | None:
    model = env.model
    body_name = object_body_name(env, name)
    if body_name is None:
        return None
    body_id = int(model.body_name2id(body_name))
    # the body's free joint is the first joint whose body id matches
    for index in range(int(model.njnt)):
        if int(model.jnt_bodyid[index]) == body_id and int(model.jnt_type[index]) == 0:
            adr = int(model.jnt_dofadr[index])
            return [float(v) for v in np.asarray(env.data.qvel[adr:adr + 6]).reshape(-1)]
    return None


#: MuJoCo ``body_xquat`` / ``body_quat`` is (w, x, y, z).  SciPy
#: ``Rotation.from_quat`` is (x, y, z, w).  Mixing them produces a wrong
#: bowl-frame relative pose.  World-frame positions, AABBs, contacts and
#: ``xy_offset_m`` never go through this conversion.
MUJOCO_QUAT_ORDER = "wxyz"
SCIPY_QUAT_ORDER = "xyzw"
_QUAT_NORM_MIN = 1e-12


def mujoco_wxyz_to_xyzw(quat) -> np.ndarray | None:
    """Convert a finite MuJoCo wxyz quaternion to SciPy xyzw.

    A missing, non-finite, or near-zero quaternion is unavailable: this
    function never substitutes the identity.
    """
    if quat is None:
        return None
    try:
        arr = np.asarray(quat, dtype=np.float64).reshape(-1)
    except Exception:  # noqa: BLE001
        return None
    if arr.size != 4 or not np.all(np.isfinite(arr)):
        return None
    n = float(np.linalg.norm(arr))
    if n < _QUAT_NORM_MIN:
        return None
    arr = arr / n
    return np.array([arr[1], arr[2], arr[3], arr[0]], dtype=np.float64)


def xyzw_to_matrix(quat_xyzw) -> np.ndarray | None:
    """SciPy-order (x, y, z, w) unit quaternion to a 3x3 rotation matrix."""
    q = np.asarray(quat_xyzw, dtype=np.float64).reshape(-1)
    if q.size != 4 or not np.all(np.isfinite(q)):
        return None
    x, y, z, w = (float(v) for v in q)
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def matrix_to_rotvec(rot: np.ndarray) -> np.ndarray:
    r = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    cos = float(np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0))
    angle = float(np.arccos(cos))
    if angle < 1e-12:
        return np.zeros(3, dtype=np.float64)
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]],
                    dtype=np.float64)
    n = float(np.linalg.norm(axis))
    if n < 1e-12:
        return np.zeros(3, dtype=np.float64)
    return axis / n * angle


def relative_pose_in_frame(*, frame_pos, frame_quat_wxyz, point_pos,
                           point_quat_wxyz) -> dict:
    """Point pose expressed in a frame given by MuJoCo wxyz quaternions.

    Returns ``available=False`` and null fields when any input is missing.
    Does not fill an identity rotation.  Numpy only: SciPy is not required.
    """
    empty = {"available": False, "relative_pos": None, "relative_rotvec": None,
             "frame_quat_xyzw": None, "point_quat_xyzw": None,
             "quat_norm_frame": None, "quat_norm_point": None,
             "reason": None}
    if any(v is None for v in (frame_pos, frame_quat_wxyz, point_pos, point_quat_wxyz)):
        empty["reason"] = "missing_input"
        return empty
    fq = np.asarray(frame_quat_wxyz, dtype=np.float64).reshape(-1)
    pq = np.asarray(point_quat_wxyz, dtype=np.float64).reshape(-1)
    if fq.size != 4 or pq.size != 4:
        empty["reason"] = "quat_not_4d"
        return empty
    n_f = float(np.linalg.norm(fq))
    n_p = float(np.linalg.norm(pq))
    xyzw_f = mujoco_wxyz_to_xyzw(fq)
    xyzw_p = mujoco_wxyz_to_xyzw(pq)
    if xyzw_f is None or xyzw_p is None:
        empty["reason"] = "quat_not_finite_or_zero"
        empty["quat_norm_frame"] = None if not np.isfinite(n_f) else n_f
        empty["quat_norm_point"] = None if not np.isfinite(n_p) else n_p
        return empty
    rb = xyzw_to_matrix(xyzw_f)
    rc = xyzw_to_matrix(xyzw_p)
    if rb is None or rc is None:
        empty["reason"] = "matrix_unavailable"
        return empty
    delta = np.asarray(point_pos, dtype=np.float64).reshape(3) - np.asarray(
        frame_pos, dtype=np.float64).reshape(3)
    rel_pos = rb.T @ delta
    rel_rot = matrix_to_rotvec(rb.T @ rc)
    return {
        "available": True,
        "relative_pos": [float(v) for v in rel_pos],
        "relative_rotvec": [float(v) for v in rel_rot],
        "frame_quat_xyzw": [float(v) for v in xyzw_f],
        "point_quat_xyzw": [float(v) for v in xyzw_p],
        "quat_norm_frame": n_f,
        "quat_norm_point": n_p,
        "reason": None,
        "quat_conversion": "mujoco_wxyz_to_scipy_xyzw",
    }


def bowl_tilt_rad_from_wxyz(quat_wxyz) -> float | None:
    """Angle between the bowl's local +z and world +z, from MuJoCo wxyz."""
    xyzw = mujoco_wxyz_to_xyzw(quat_wxyz)
    if xyzw is None:
        return None
    rot = xyzw_to_matrix(xyzw)
    if rot is None:
        return None
    up = rot @ np.array([0.0, 0.0, 1.0])
    c = float(np.clip(up[2], -1.0, 1.0))
    return float(np.arccos(c))


def payload_state(env, *, cheese: str = "cream_cheese_1",
                  bowl: str = "akita_black_bowl_1") -> dict:
    """Cheese-in-bowl geometry, contact, relative pose and velocity (oracle)."""
    contact = check_contact(env, bowl, cheese)
    cpos = body_pos(env, cheese)
    bpos = body_pos(env, bowl)
    cq = body_quat(env, cheese)
    bq = body_quat(env, bowl)
    cheese_box = world_aabb(env, cheese)
    bowl_box = world_aabb(env, bowl)
    vel = free_joint_velocity(env, cheese)
    out: dict[str, Any] = {
        "available": all(v is not None for v in (cpos, bpos, cheese_box, bowl_box)),
        "cheese_body": object_body_name(env, cheese),
        "bowl_body": object_body_name(env, bowl),
        "contact": contact["contact"],
        "contact_hits": contact["hits"],
        "cheese_pos": None if cpos is None else [float(v) for v in cpos],
        "bowl_pos": None if bpos is None else [float(v) for v in bpos],
        "cheese_quat": None if cq is None else [float(v) for v in cq],
        "bowl_quat": None if bq is None else [float(v) for v in bq],
        "cheese_aabb": cheese_box,
        "bowl_aabb": bowl_box,
        "cheese_velocity": vel,
        "speed_m_s": None if vel is None else float(np.linalg.norm(vel[:3])),
        "source": "mujoco body_xpos/xquat, geom_aabb, free-joint qvel (oracle)",
        "quat_order": MUJOCO_QUAT_ORDER,
        "quat_order_note": ("body_xquat is MuJoCo wxyz. relative_pos_in_bowl converts "
                            "to SciPy xyzw before Rotation.from_quat. xy_offset_m does not."),
    }
    if out["available"]:
        out["xy_offset_m"] = float(np.linalg.norm(np.asarray(cpos)[:2] - np.asarray(bpos)[:2]))
        out["cheese_zmin"] = float(cheese_box["low"][2])
        out["bowl_zmax"] = float(bowl_box["high"][2])
        out["cheese_bottom_below_bowl_rim_m"] = float(bowl_box["high"][2] - cheese_box["low"][2])
    # relative pose in the bowl frame: convert wxyz -> xyzw, never invent identity
    if cpos is not None and bpos is not None and cq is not None and bq is not None:
        rel = relative_pose_in_frame(frame_pos=bpos, frame_quat_wxyz=bq,
                                     point_pos=cpos, point_quat_wxyz=cq)
        out["relative_pos_in_bowl"] = rel["relative_pos"]
        out["relative_rotvec_in_bowl"] = rel["relative_rotvec"]
        out["relative_pose_available"] = rel["available"]
        out["relative_pose_reason"] = rel["reason"]
        out["bowl_tilt_rad"] = bowl_tilt_rad_from_wxyz(bq)
    else:
        out["relative_pos_in_bowl"] = None
        out["relative_rotvec_in_bowl"] = None
        out["relative_pose_available"] = False
        out["relative_pose_reason"] = "missing_pos_or_quat"
        out["bowl_tilt_rad"] = None
    return out


# Payload thresholds, frozen before the run.  Each one is anchored to something
# that already exists in the scene or in LIBERO's own code, never to a number
# picked to make a rollout pass.
PAYLOAD_THRESHOLDS = {
    "contact_required": True,
    "max_xy_offset_m": ON_XY_TOL_M,                 # LIBERO's own On tolerance
    "max_speed_m_s": 0.02,                          # "at rest at hand-off"
    "min_rim_margin_m": 0.010,                      # cheese bottom below the bowl rim
    "support_window_checks": 5,                     # consecutive step-aligned checks
    "source": {
        "max_xy_offset_m": "ObjectState.check_ontop xy tolerance (<0.03 m)",
        "max_speed_m_s": "declared: hand-off requires a settled payload",
        "min_rim_margin_m": "declared: seated inside the cavity, not balanced on the rim",
        "support_window_checks": "declared: the atom must hold on 5 consecutive checked steps",
    },
}


def payload_ready(state: dict, window_flags: list[bool] | None = None) -> dict:
    """Payload readiness against the frozen thresholds (never touches the native verdict)."""
    th = PAYLOAD_THRESHOLDS
    checks = []
    if not state.get("available"):
        return {"id": "payload_ready", "available": False, "passed": None,
                "reason": "payload_state_unavailable", "checks": checks,
                "thresholds": th}
    flags = window_flags if window_flags is not None else []
    window_ok = (len(flags) >= int(th["support_window_checks"])
                 and all(bool(f) for f in flags[-int(th["support_window_checks"]):]))
    contact = state.get("contact", None)
    # The observation itself decides.  The threshold constant is not a substitute
    # for a missing or false contact reading.
    if not isinstance(contact, bool):
        contact_ok = None
    else:
        contact_ok = bool(contact) if th["contact_required"] else True
    rows = [
        ("contact", contact, contact_ok),
        ("xy_offset_m", state.get("xy_offset_m"),
         None if state.get("xy_offset_m") is None else state["xy_offset_m"] <= th["max_xy_offset_m"]),
        ("speed_m_s", state.get("speed_m_s"),
         None if state.get("speed_m_s") is None else state["speed_m_s"] <= th["max_speed_m_s"]),
        ("rim_margin_m", state.get("cheese_bottom_below_bowl_rim_m"),
         None if state.get("cheese_bottom_below_bowl_rim_m") is None
         else state["cheese_bottom_below_bowl_rim_m"] >= th["min_rim_margin_m"]),
        ("support_window", window_ok, window_ok),
    ]
    for name, observed, ok in rows:
        checks.append({"id": name, "observed": observed, "passed": ok})
    if any(row[2] is None for row in rows):
        passed = None
    else:
        passed = all(bool(row[2]) for row in rows)
    return {
        "id": "payload_ready",
        "available": True,
        "passed": passed,
        "checks": checks,
        "window_len": len(flags),
        "window_checks": int(th["support_window_checks"]),
        "thresholds": th,
        "note": ("declared measurement; it is not a LIBERO predicate and cannot change a "
                 "native verdict"),
        "inputs": {
            "contact": "payload_state.check_contact on the live geoms; false refuses, "
                       "None or a non-boolean is unavailable and does not pass",
            "xy_offset_m": "horizontal distance between cheese and bowl body origins; "
                           "None is unavailable",
            "speed_m_s": "linear speed of the cheese free joint; None is unavailable. "
                         "The 0.02 m/s bound is the rest check, not a limit on policy motion",
            "rim_margin_m": "bowl rim z minus cheese bottom z; None is unavailable",
            "support_window": "the last 5 caller-supplied step flags must all be true; "
                              "a short or empty window does not pass",
        },
    }


__all__ = [
    "COMPOSITE_PROTOCOL", "ON_XY_TOL_M", "PAYLOAD_THRESHOLDS", "TURNON_MIN_QPOS",
    "eval_composite",
    "body_pos", "body_quat", "bowl_tilt_rad_from_wxyz", "check_contact", "contact_geoms",
    "eval_joint_atoms",
    "matrix_to_rotvec", "mujoco_wxyz_to_xyzw", "relative_pose_in_frame", "xyzw_to_matrix",
    "evaluate_atom", "free_joint_velocity", "object_body_name", "on_object_object",
    "on_site_under", "payload_ready", "payload_state", "site_geometry", "site_parent",
    "turnon", "world_aabb",
]
