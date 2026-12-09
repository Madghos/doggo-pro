"""Interactive park preview for the Unitree A1 simulation."""

import time
from pathlib import Path

import mujoco
import mujoco.viewer

from dog_sim.obstacle import add_obstacle

PARK_SCENE = Path(__file__).resolve().with_name("park.xml")


def launch_park(model, data):
    return mujoco.viewer.launch_passive(
        model, data, show_left_ui=False, show_right_ui=False
    )


class ParkViewer:
    """Mirror an active rollout in the park viewer."""

    def __init__(self, source, *, obstacle_enabled=False):
        spec = mujoco.MjSpec.from_file(str(PARK_SCENE))
        if obstacle_enabled:
            add_obstacle(spec)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.copy_pose(source)
        mujoco.mj_forward(self.model, self.data)
        self.viewer = launch_park(self.model, self.data)

    def copy_pose(self, source):
        self.data.time = source.time
        self.data.qpos[:] = source.qpos
        self.data.mocap_pos[:] = source.mocap_pos
        self.data.mocap_quat[:] = source.mocap_quat

    def sync(self, source):
        if self.viewer.is_running():
            with self.viewer.lock():
                self.copy_pose(source)
            self.viewer.sync(state_only=True)

    def close(self):
        self.viewer.close()


def main():
    model = mujoco.MjModel.from_xml_path(str(PARK_SCENE))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    data.mocap_pos[model.body("goal_marker").mocapid[0], :2] = [1.2, 0.0]
    mujoco.mj_forward(model, data)

    frame_interval = 1 / 60
    steps = max(1, round(frame_interval / model.opt.timestep))
    with launch_park(model, data) as viewer:
        while viewer.is_running():
            frame_start = time.perf_counter()
            mujoco.mj_step(model, data, nstep=steps)
            viewer.sync()
            time.sleep(max(0, steps * model.opt.timestep - (time.perf_counter() - frame_start)))


if __name__ == "__main__":
    main()
