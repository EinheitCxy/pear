"""Solve a grip-center pose against a scratch MuJoCo state."""

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def solve_ik(m, fk, ids, pads, initial, xyz, rotation):
    def error(q):
        fk.qpos[m.jnt_qposadr[ids]] = q
        mj.mj_kinematics(m, fk)
        a, b = [fk.body(m.geom_bodyid[i]) for i in pads]
        R = a.xmat.reshape(3, 3)
        center = (a.xpos + b.xpos) / 2 + 0.012 * R[:, 2]
        if rotation is not None:
            return np.r_[center - xyz, 0.15 * (rotation * Rotation.from_matrix(R).inv()).as_rotvec()]
        return np.r_[center - xyz, 0.15 * (R[:, 2] + [0, 0, 1]), 0.15 * R[0, 0]]

    sol = least_squares(error, initial, bounds=m.jnt_range[ids].T, max_nfev=60)
    if np.linalg.norm(sol.fun) > 0.002:
        raise ValueError("Unreachable grip center")
    return sol.x
