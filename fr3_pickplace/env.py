"""Pick-and-place environment: Franka Research 3 in MuJoCo.

Action (4,): end-effector position delta in metres per step (x, y, z, each in [-1, 1] scaled by
MAX_DELTA) and a gripper command in [-1, 1] (-1 = open, +1 = closed).
Joint targets come from damped least-squares inverse kinematics that also holds the gripper
pointing straight down, so a policy only has to learn the 4-D Cartesian behaviour.
"""
import numpy as np
import mujoco
from .scene import build_model, CUBE_HALF

MAX_DELTA = 0.02            # metres per control step at action = 1
N_SUBSTEPS = 10             # physics steps per control step (control at 50 Hz with dt = 0.002)
TCP_OFFSET = np.array([0, 0, 0.1034])   # fingertip centre in the hand frame
R_DOWN = np.diag([-1.0, 1.0, -1.0])     # gripper pointing down
HOME_Q = np.array([0, -0.2, 0, -2.2, 0, 2.0, -0.7854])
CUBE_X = (0.45, 0.65)
CUBE_Y = (-0.20, 0.20)
GOAL_X = (0.45, 0.65)
GOAL_Y = (-0.20, 0.20)
MIN_CUBE_GOAL_DIST = 0.12
SUCCESS_DIST = 0.03


class PickPlaceEnv:
    def __init__(self, max_steps=200, seed=0, img_size=(96, 96)):
        self.model = build_model()
        self.data = mujoco.MjData(self.model)
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.img_size = img_size
        self._renderer = None
        m = self.model
        self.hand_id = m.body("h_hand").id
        self.cube_id = m.body("cube").id
        self.goal_mocap = m.body_mocapid[m.body("goal").id]
        self.arm_dofs = np.arange(7)
        self.cube_qadr = m.joint("cube_free").qposadr[0]
        self.t = 0

    # ---- kinematics -------------------------------------------------------------------------
    def tcp(self):
        d = self.data
        R = d.xmat[self.hand_id].reshape(3, 3)
        return d.xpos[self.hand_id] + R @ TCP_OFFSET, R

    def _ik_step(self, target_pos, iters=1, damping=1e-2):
        """One or more damped least-squares steps on a scratch copy of the arm state."""
        m, d = self.model, self.data
        q = d.qpos[:7].copy()
        scratch = mujoco.MjData(m)
        scratch.qpos[:] = d.qpos
        for _ in range(iters):
            mujoco.mj_kinematics(m, scratch)
            mujoco.mj_comPos(m, scratch)
            R = scratch.xmat[self.hand_id].reshape(3, 3)
            p = scratch.xpos[self.hand_id] + R @ TCP_OFFSET
            jacp = np.zeros((3, m.nv)); jacr = np.zeros((3, m.nv))
            mujoco.mj_jac(m, scratch, jacp, jacr, p, self.hand_id)
            err_p = target_pos - p
            # orientation error as rotation vector of R_down R^T
            Re = R_DOWN @ R.T
            err_r = np.zeros(3)
            mujoco.mju_quat2Vel(err_r, self._mat2quat(Re), 1.0)
            J = np.vstack([jacp[:, :7], jacr[:, :7]])
            e = np.concatenate([err_p, err_r])
            dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), e)
            q = q + dq
            lo, hi = m.jnt_range[:7, 0], m.jnt_range[:7, 1]
            q = np.clip(q, lo, hi)
            scratch.qpos[:7] = q
        return q

    @staticmethod
    def _mat2quat(R):
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, R.reshape(-1))
        return q

    # ---- gym-like API -----------------------------------------------------------------------
    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[:7] = HOME_Q
        d.ctrl[:7] = HOME_Q
        d.ctrl[7] = 255
        cube_xy = np.array([self.rng.uniform(*CUBE_X), self.rng.uniform(*CUBE_Y)])
        while True:
            goal_xy = np.array([self.rng.uniform(*GOAL_X), self.rng.uniform(*GOAL_Y)])
            if np.linalg.norm(goal_xy - cube_xy) > MIN_CUBE_GOAL_DIST:
                break
        d.qpos[self.cube_qadr:self.cube_qadr + 3] = [*cube_xy, CUBE_HALF]
        d.qpos[self.cube_qadr + 3:self.cube_qadr + 7] = [1, 0, 0, 0]
        d.mocap_pos[self.goal_mocap] = [*goal_xy, 0.002]
        mujoco.mj_forward(m, d)
        # settle the arm into the downward-pointing start pose above the table
        start = np.array([0.40, 0.0, 0.25])
        for _ in range(60):
            q = self._ik_step(start)
            d.ctrl[:7] = q
            for _ in range(N_SUBSTEPS):
                mujoco.mj_step(m, d)
        self.target = self.tcp()[0].copy()
        self.grip = 0.0
        self.t = 0
        return self.obs()

    def obs(self):
        d = self.data
        tcp, _ = self.tcp()
        cube = d.xpos[self.cube_id].copy()
        goal = d.mocap_pos[self.goal_mocap].copy()
        width = d.qpos[7] + d.qpos[8]
        return {
            "state": np.concatenate([d.qpos[:7], [width], tcp, cube, goal]).astype(np.float32),
        }

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
        m, d = self.model, self.data
        self.target = self.target + MAX_DELTA * a[:3]
        self.target[2] = max(self.target[2], 0.0)
        q = self._ik_step(self.target)
        d.ctrl[:7] = q
        d.ctrl[7] = 255.0 if a[3] < 0 else 0.0     # Franka hand: 255 = open, 0 = closed
        for _ in range(N_SUBSTEPS):
            mujoco.mj_step(m, d)
        self.t += 1
        cube = d.xpos[self.cube_id]
        goal = d.mocap_pos[self.goal_mocap]
        dist = np.linalg.norm(cube[:2] - goal[:2])
        success = bool(dist < SUCCESS_DIST and cube[2] < CUBE_HALF + 0.01)
        done = success or self.t >= self.max_steps
        return self.obs(), float(-dist), done, {"success": success, "dist": float(dist)}

    def render(self, camera="front", size=None):
        h, w = size or (480, 640)
        if self._renderer is None or (self._renderer.height, self._renderer.width) != (h, w):
            self._renderer = mujoco.Renderer(self.model, h, w)
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render()
