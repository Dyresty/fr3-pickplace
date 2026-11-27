"""Scripted pick-and-place expert. Uses privileged state (cube and goal positions)."""
import numpy as np
from .env import MAX_DELTA, CUBE_HALF

HOVER = 0.15
GRASP_Z = CUBE_HALF - 0.004
PLACE_Z = CUBE_HALF + 0.012


class ScriptedExpert:
    def __init__(self, noise=0.0, rng=None):
        self.noise = noise
        self.rng = rng or np.random.default_rng(0)
        self.reset()

    def reset(self):
        self.phase = 0
        self.timer = 0

    def _goto(self, tcp, wp, tol):
        err = wp - tcp
        return np.clip(err / MAX_DELTA, -1, 1), np.linalg.norm(err) < tol

    def act(self, state):
        tcp, cube, goal = state[8:11], state[11:14], state[14:17]
        grip = -1.0
        if self.phase == 0:      # above cube
            a, ok = self._goto(tcp, np.array([cube[0], cube[1], HOVER]), 0.01)
            if ok: self.phase = 1
        elif self.phase == 1:    # descend
            a, ok = self._goto(tcp, np.array([cube[0], cube[1], GRASP_Z]), 0.006)
            if np.linalg.norm(tcp[:2] - cube[:2]) > 0.006:
                a[2] = 0.0                      # only descend once centred over the cube
            if ok: self.phase, self.timer = 2, 0
        elif self.phase == 2:    # close
            a, grip = np.zeros(3), 1.0
            self.timer += 1
            if self.timer > 20: self.phase = 3
        elif self.phase == 3:    # lift
            grip = 1.0
            a, ok = self._goto(tcp, np.array([tcp[0], tcp[1], HOVER]), 0.01)
            if ok: self.phase = 4
        elif self.phase == 4:    # carry
            grip = 1.0
            a, ok = self._goto(tcp, np.array([goal[0], goal[1], HOVER]), 0.01)
            if ok: self.phase = 5
        elif self.phase == 5:    # lower
            grip = 1.0
            a, ok = self._goto(tcp, np.array([goal[0], goal[1], PLACE_Z]), 0.006)
            if ok: self.phase, self.timer = 6, 0
        elif self.phase == 6:    # release
            a, grip = np.zeros(3), -1.0
            self.timer += 1
            if self.timer > 8: self.phase = 7
        else:                    # retreat
            a, _ = self._goto(tcp, np.array([tcp[0], tcp[1], HOVER]), 0.01)
        if grip > 0:
            a = a * 0.35                        # move gently while holding the cube
        if self.noise > 0 and self.phase in (0, 1, 3, 4, 5, 7):
            a = np.clip(a + self.rng.normal(0, self.noise, 3), -1, 1)
        return np.array([*a, grip], dtype=np.float32)
