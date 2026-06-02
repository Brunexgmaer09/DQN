import os
import math
import pygame
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from pendulo_core import Pendulo, X_MAX, MAX_VX, MAX_OM, MAX_STEPS

_N_OBS      = 11   # x, vx, sin1, cos1, om1, sin2, cos2, om2, sin3, cos3, om3
_STEP_LIMIT = MAX_STEPS


ANGULO_MIN  = 0.03   # ~2° — quase vertical no inicio
ANGULO_MAX  = 0.15   # ~8.6° — desvio normal do reiniciar original


class AmbientePendulo(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, render_mode=None):
        super().__init__()
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
        pygame.init()
        pygame.display.set_mode((1, 1))

        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(_N_OBS,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(3)
        self._p          = Pendulo()
        self.max_angulo  = ANGULO_MAX

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        ang = self.max_angulo
        self._p.reiniciar_curriculum(ang)
        self._steps = 0
        return self._obs(), {}

    def step(self, acao: int):
        self._p.passo(int(acao))
        self._steps += 1
        truncado  = self._steps >= _STEP_LIMIT
        terminado = False
        return self._obs(), float(self._p.recomp), terminado, truncado, {}

    def _obs(self) -> np.ndarray:
        p = self._p
        return np.array([
            p.x      / X_MAX,
            p.vx     / MAX_VX,
            math.sin(p.theta1),
            math.cos(p.theta1),
            p.omega1 / MAX_OM,
            math.sin(p.theta2),
            math.cos(p.theta2),
            p.omega2 / MAX_OM,
            math.sin(p.theta3),
            math.cos(p.theta3),
            p.omega3 / MAX_OM,
        ], dtype=np.float32).clip(-1.0, 1.0)

    def render(self):
        pass

    def close(self):
        pygame.quit()
