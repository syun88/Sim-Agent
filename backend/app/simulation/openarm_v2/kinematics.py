"""Read-only IK evaluation of the attached official OpenArm model.

The compiled model is shared with the metadata reader, but every solve owns a private
MjData snapshot. Only forward kinematics and Jacobians are evaluated here; Genesis owns
all dynamics, live poses, contacts and motor execution.
"""
from __future__ import annotations

from weakref import WeakKeyDictionary

import numpy as np

from backend.app.simulation.openarm_v2.definition import ARM_JOINTS, EE_SITES

_MODEL_STATIC_CACHE: WeakKeyDictionary[object, dict] = WeakKeyDictionary()
_ARM_CLEARANCE_CACHE: WeakKeyDictionary[object, dict[int, tuple]] = WeakKeyDictionary()
_ARM_META_CACHE: WeakKeyDictionary[object, dict[str, tuple]] = WeakKeyDictionary()


def _arm_meta_info(mj, model, side: str):
    try:
        per_side = _ARM_META_CACHE.get(model)
    except TypeError:
        per_side = None
    if per_side is not None and side in per_side:
        return per_side[side]
    joints = np.array([mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, name)
                       for name in ARM_JOINTS[side]])
    positions = model.jnt_qposadr[joints]
    dofs = model.jnt_dofadr[joints]
    if len(dofs) > 0 and np.array_equal(dofs, np.arange(dofs[0], dofs[-1] + 1)):
        dof_sel = slice(int(dofs[0]), int(dofs[-1]) + 1)
    else:
        dof_sel = dofs
    positions.setflags(write=False)
    dofs.setflags(write=False)
    site = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, EE_SITES[side])
    info = (positions, dofs, dof_sel, site)
    try:
        if per_side is None:
            per_side = {}
            _ARM_META_CACHE[model] = per_side
        per_side[side] = info
    except TypeError:
        pass
    return info


def _model_static_info(mj, model):
    cached = _MODEL_STATIC_CACHE.get(model)
    if cached is not None:
        return cached
    body_names = tuple(mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, int(b)) or '' for b in model.geom_bodyid)
    geom_names = tuple(mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, int(g)) or '' for g in range(model.ngeom))
    free_qpos = {}
    for body in range(model.nbody):
        if not model.body_jntnum[body]:
            continue
        joint = int(model.body_jntadr[body])
        if model.jnt_type[joint] != mj.mjtJoint.mjJNT_FREE:
            continue
        name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, body)
        if name:
            free_qpos[name] = int(model.jnt_qposadr[joint])
    info = {
        'body_names': body_names,
        'geom_names': geom_names,
        'free_qpos': free_qpos,
    }
    _MODEL_STATIC_CACHE[model] = info
    return info


def _arm_clearance_info(mj, model, root: int):
    per_root = _ARM_CLEARANCE_CACHE.get(model)
    if per_root is None:
        per_root = {}
        _ARM_CLEARANCE_CACHE[model] = per_root
    cached = per_root.get(root)
    if cached is not None:
        return cached
    descendants = set()
    for body in range(model.nbody):
        ancestor = body
        while ancestor and ancestor != root:
            ancestor = int(model.body_parentid[ancestor])
        if ancestor == root:
            descendants.add(body)
    moving = np.array([int(b) in descendants for b in model.geom_bodyid], dtype=bool)
    moving.setflags(write=False)
    moving_geoms = np.flatnonzero(moving)
    moving_geoms.setflags(write=False)
    res = (moving, moving_geoms)
    per_root[root] = res
    return res


class OfficialArmKinematics:
    def __init__(self, model, qpos: np.ndarray, side: str):
        import mujoco

        self._mj = mujoco
        self._model = model
        self._data = mujoco.MjData(model)
        self._data.qpos[:] = qpos
        self._positions, self._dofs, self._dof_sel, self._site = _arm_meta_info(mujoco, model, side)
        self._linear = np.zeros((3, model.nv))
        self._angular = np.zeros((3, model.nv))
        self._scratch_data = None

    def evaluate(self, joints: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        self._data.qpos[self._positions] = joints
        self._mj.mj_kinematics(self._model, self._data)
        self._mj.mj_comPos(self._model, self._data)
        self._mj.mj_jacSite(self._model, self._data, self._linear, self._angular, self._site)
        return (self._data.site_xpos[self._site].copy(),
                self._data.site_xmat[self._site].reshape(3, 3).copy(),
                self._linear[:, self._dof_sel].copy(), self._angular[:, self._dof_sel].copy())

    def evaluate_into(self, joints: np.ndarray, jac_out: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate FK + site Jacobian directly into caller-owned `(6, n_dof)` buffer `jac_out`."""
        self._data.qpos[self._positions] = joints
        self._mj.mj_kinematics(self._model, self._data)
        self._mj.mj_comPos(self._model, self._data)
        self._mj.mj_jacSite(self._model, self._data, self._linear, self._angular, self._site)
        jac_out[:3] = self._linear[:, self._dof_sel]
        jac_out[3:] = self._angular[:, self._dof_sel]
        return self._data.site_xpos[self._site], self._data.site_xmat[self._site].reshape(3, 3)

    def evaluate_pose(self, joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate FK site pose only (without COM/Jacobian)."""
        self._data.qpos[self._positions] = joints
        self._mj.mj_kinematics(self._model, self._data)
        return self._data.site_xpos[self._site].copy(), self._data.site_xmat[self._site].reshape(3, 3).copy()

    def _prepare_clearance_data(self, objects):
        from backend.app.simulation.transform import mat_to_quat
        mj, model = self._mj, self._model
        if self._scratch_data is None:
            self._scratch_data = mj.MjData(model)
        data = self._scratch_data
        data.qpos[:] = self._data.qpos
        static = _model_static_info(mj, model)
        free_qpos = static['free_qpos']
        # Park XML free-joint props absent from `objects` (e.g. non-existent scene props or
        # currently held objects) far outside the workspace so mj_collision() never hits ghosts.
        for park_idx, (name, address) in enumerate(free_qpos.items()):
            if name not in objects:
                data.qpos[address:address + 3] = (10.0 + park_idx, 10.0, 10.0)
                data.qpos[address + 3:address + 7] = (1.0, 0.0, 0.0, 0.0)
        placed = 0
        for name, (position, rotation) in objects.items():
            address = free_qpos.get(name)
            if address is None:
                continue
            data.qpos[address:address + 3] = position
            data.qpos[address + 3:address + 7] = mat_to_quat(rotation)
            placed += 1
        root = int(model.jnt_bodyid[model.dof_jntid[self._dofs[0]]])
        moving, moving_geoms = _arm_clearance_info(mj, model, root)
        return data, placed, static, moving, moving_geoms

    def path_minimum_clearance(self, waypoints, objects, resolution=.025, *, allowed_contacts=None,
                               curve=None, ceiling=.05):
        """The smallest gap between this arm and the scene objects anywhere along a path.

        A boolean screen can only say pass or fail, so a search over candidate angles had nothing to rank
        them by. This returns the number: the minimum `mj_geomDistance` over sampled configurations, capped
        at `ceiling` - a path with nothing within the ceiling radius reports the ceiling, because "far from
        everything" and "0.05 m of room" are the same answer for a search that is ranking candidates.
        Negative means the arm is inside something. `None` means the scene held no object this arm could be
        measured against, which a caller must treat as unknown rather than clear.
        """
        waypoints = [np.asarray(point, float) for point in waypoints]
        mj, model = self._mj, self._model
        data, placed, static, _, moving_geoms = self._prepare_clearance_data(objects)
        if not placed or not len(moving_geoms):
            return None
        names = static['body_names']
        allowed_contacts = allowed_contacts or {}
        prop_geoms = [i for i, name in enumerate(names) if name in objects]
        samples = []
        for start, end in zip(waypoints, waypoints[1:]):
            count = max(2, int(np.ceil(np.max(abs(end-start))/resolution))+1)
            samples.extend(np.linspace(start, end, count))
        if curve is not None:
            samples = curve(np.unique(np.r_[np.linspace(0., 1., max(30, 2*len(samples))), curve.x]))
        smallest = None
        geom_rbound = model.geom_rbound
        moving_rbound = geom_rbound[moving_geoms]
        for joints in samples:
            data.qpos[self._positions] = joints
            mj.mj_kinematics(model, data)
            geom_xpos = data.geom_xpos
            moving_xpos = geom_xpos[moving_geoms]
            for prop in prop_geoms:
                b = names[prop]
                nearby = moving_geoms[np.linalg.norm(moving_xpos - geom_xpos[prop], axis=1)
                                      < moving_rbound + geom_rbound[prop] + ceiling]
                for geom in nearby:
                    a = names[int(geom)]
                    if b in allowed_contacts.get(a, set()) or a in allowed_contacts.get(b, set()):
                        continue
                    gap = mj.mj_geomDistance(model, data, int(geom), prop, ceiling, None)
                    if smallest is None or gap < smallest:
                        smallest = gap
        # Nothing within the ceiling radius is not an unknown: it is the ceiling, saturated.
        return float(ceiling) if smallest is None else float(smallest)

    def path_clearance_detail(self, waypoints, objects, resolution=.025, *, allowed_contacts=None,
                              curve=None, ceiling=.05):
        """Where the path is tightest: the gap, which geoms, and which sample.

        A single number cannot answer "the model says 30 mm but the finger touched". This returns the pair and
        the configuration so the disagreement can be located instead of argued about.
        """
        waypoints = [np.asarray(point, float) for point in waypoints]
        mj, model = self._mj, self._model
        data, placed, static, _, moving_geoms = self._prepare_clearance_data(objects)
        if not placed or not len(moving_geoms):
            return None
        names = static['body_names']
        geom_names = static['geom_names']
        allowed_contacts = allowed_contacts or {}
        prop_geoms = np.flatnonzero([name in objects for name in names])
        samples = []
        for start, end in zip(waypoints, waypoints[1:]):
            count = max(2, int(np.ceil(np.max(abs(end - start)) / resolution)) + 1)
            samples.extend(np.linspace(start, end, count))
        if curve is not None:
            samples = curve(np.unique(np.r_[np.linspace(0., 1., max(30, 2 * len(samples))), curve.x]))
        smallest, at_sample, at_pair = None, None, None
        geom_rbound = model.geom_rbound
        moving_rbound = geom_rbound[moving_geoms]
        prop_rbound = geom_rbound[prop_geoms]
        rbound_limit = moving_rbound[:, None] + prop_rbound[None, :] + ceiling
        for index, joints in enumerate(samples):
            data.qpos[self._positions] = joints
            mj.mj_kinematics(model, data)
            if not len(prop_geoms):
                continue
            geom_xpos = data.geom_xpos
            dists = np.linalg.norm(
                geom_xpos[moving_geoms, None, :] - geom_xpos[None, prop_geoms, :],
                axis=2,
            )
            g_indices, p_indices = np.nonzero(dists <= rbound_limit)
            for gi, pi in zip(g_indices.tolist(), p_indices.tolist()):
                g_int = int(moving_geoms[gi])
                p_int = int(prop_geoms[pi])
                a = names[g_int]
                b = names[p_int]
                if b in allowed_contacts.get(a, set()) or a in allowed_contacts.get(b, set()):
                    continue
                gap = float(mj.mj_geomDistance(model, data, g_int, p_int, ceiling, None))
                if smallest is None or gap < smallest:
                    smallest = gap
                    at_sample = index
                    at_pair = (geom_names[g_int], geom_names[p_int], str(a), str(b))
        if smallest is None:
            return {'gap_m': float(ceiling), 'pair': None, 'sample': None, 'samples': len(samples)}
        return {'gap_m': float(smallest), 'pair': at_pair, 'sample': int(at_sample),
                'samples': len(samples)}

    def empty_arm_path_is_clear(self, waypoints, objects, resolution=.025, *, allowed_contacts=None, curve=None,
                                minimum_object_clearance=0., allow_clearance_exit=False,
                                object_clearances=None):
        """Screen joint segments against the current scene in private FK data.

        Only geometric queries are performed. Free object joints are unnamed in
        the attached model, so copy their *observed* poses explicitly instead of
        accidentally screening against the original layout.
        """
        mj, model = self._mj, self._model
        data, _, static, moving, moving_geoms = self._prepare_clearance_data(objects)
        names = static['body_names']
        allowed_contacts = allowed_contacts or {}
        object_clearances = object_clearances or {}
        prop_geoms = [i for i, name in enumerate(names) if name in objects]
        samples = []
        for start, end in zip(waypoints, waypoints[1:]):
            count = max(2, int(np.ceil(np.max(abs(end-start))/resolution))+1)
            samples.extend(np.linspace(start, end, count))
        if curve is not None:
            samples = curve(np.unique(np.r_[np.linspace(0.,1.,max(30,2*len(samples))),curve.x]))
        initial_gaps = {}
        if minimum_object_clearance and allow_clearance_exit:
            data.qpos[self._positions] = waypoints[0]
            mj.mj_kinematics(model, data)
            for prop in prop_geoms:
                b = names[prop]
                clearance = object_clearances.get(b, minimum_object_clearance)
                for geom in moving_geoms:
                    g_int = int(geom)
                    a = names[g_int]
                    if b in allowed_contacts.get(a, set()) or a in allowed_contacts.get(b, set()):
                        continue
                    gap = mj.mj_geomDistance(model, data, g_int, prop, clearance, None)
                    initial_gaps[g_int, prop] = min(clearance, max(0., gap - .0001))
        geom_rbound = model.geom_rbound
        moving_rbound = geom_rbound[moving_geoms]
        last_index = len(samples) - 1
        for index, joints in enumerate(samples):
            data.qpos[self._positions] = joints
            mj.mj_kinematics(model, data)
            mj.mj_collision(model, data)
            if minimum_object_clearance:
                # Endpoint tolerance and dynamic tracking need positive room,
                # not merely the absence of nominal mesh penetration.
                geom_xpos = data.geom_xpos
                moving_xpos = geom_xpos[moving_geoms]
                for prop in prop_geoms:
                    b = names[prop]
                    clearance = object_clearances.get(b, minimum_object_clearance)
                    nearby = moving_geoms[np.linalg.norm(moving_xpos - geom_xpos[prop], axis=1)
                                          < moving_rbound + geom_rbound[prop] + clearance]
                    for g in nearby:
                        g_int = int(g)
                        a = names[g_int]
                        if b in allowed_contacts.get(a, set()) or a in allowed_contacts.get(b, set()):
                            continue
                        thresh = initial_gaps.get((g_int, prop), clearance) if index < last_index else clearance
                        if mj.mj_geomDistance(model, data, g_int, prop, clearance, None) < thresh:
                            return False
            for contact in data.contact:
                if contact.dist >= -.0005 or not any(moving[int(g)] for g in contact.geom):
                    continue
                a, b = (names[int(g)] for g in contact.geom)
                if b in allowed_contacts.get(a, set()) or a in allowed_contacts.get(b, set()):
                    continue
                if contact.dist < -.0005:
                    return False
        return True



class OfficialGravityKinematics:
    """Gravity lever arms from the official model; no dynamics solver is stepped.

    This avoids querying every live link Jacobian on both CPU and GPU. Input is
    always the actual Genesis configuration; only the known robot's own mass is
    compensated, so payloads and fluid still exert their real forces in Genesis.
    """
    def __init__(self, model):
        import mujoco
        self._mj, self._model = mujoco, model
        self._data = mujoco.MjData(model)
        self._jac = np.zeros((3, model.nv))
        self._dofs = {}
        self._bodies = {}
        for side in ARM_JOINTS:
            joints = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in ARM_JOINTS[side]]
            self._dofs[side] = model.jnt_dofadr[joints]
            self._bodies[side] = [i for i in range(model.nbody)
                                  if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or "").startswith(f"openarm_{side}_")]

    def evaluate(self, qpos: np.ndarray, gravity: np.ndarray) -> dict[str, np.ndarray]:
        self._data.qpos[:] = qpos
        self._mj.mj_kinematics(self._model, self._data)
        self._mj.mj_comPos(self._model, self._data)
        torques = {}
        for side, bodies in self._bodies.items():
            torque = np.zeros(7)
            for body in bodies:
                self._mj.mj_jacBodyCom(self._model, self._data, self._jac, None, body)
                torque -= self._jac[:, self._dofs[side]].T @ (self._model.body_mass[body] * gravity)
            torques[side] = torque
        return torques
