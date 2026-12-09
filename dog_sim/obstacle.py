"""A movable box shared by the simulator and park viewer."""

from dataclasses import dataclass

import mujoco
import numpy as np


BOX_BODY = "route_obstacle"
BOX_GEOM = "route_obstacle_box"
BOX_HALF_SIZE = (0.24, 0.23, 0.22)


@dataclass(frozen=True)
class Obstacle:
    x: float
    y: float
    yaw: float = 0.0

    def __post_init__(self):
        if not np.isfinite((self.x, self.y, self.yaw)).all():
            raise ValueError("Obstacle x, y and yaw must be finite.")

    def place(self, data: mujoco.MjData, mocap_id: int) -> None:
        data.mocap_pos[mocap_id] = (self.x, self.y, BOX_HALF_SIZE[2] + 0.005)
        half_yaw = self.yaw / 2
        data.mocap_quat[mocap_id] = (np.cos(half_yaw), 0, 0, np.sin(half_yaw))


def add_obstacle(spec: mujoco.MjSpec) -> None:
    # A reset with no obstacle leaves the box outside the scene.
    body = spec.worldbody.add_body(name=BOX_BODY, mocap=True, pos=(0, 0, -5))
    body.add_geom(
        name=BOX_GEOM,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=BOX_HALF_SIZE,
        rgba=(0.86, 0.34, 0.12, 1),
    )
