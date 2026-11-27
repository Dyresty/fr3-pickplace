"""Build the MuJoCo scene: Franka Research 3 arm + Franka hand + table + cube + goal."""
from pathlib import Path
import mujoco

ASSETS = Path(__file__).resolve().parent.parent / "assets_fr3"

TABLE_Z = 0.0          # table top height in world frame
CUBE_HALF = 0.02


def build_model() -> mujoco.MjModel:
    arm = mujoco.MjSpec.from_file(str(ASSETS / "fr3.xml"))
    hand = mujoco.MjSpec.from_file(str(ASSETS / "hand.xml"))
    site = arm.site("attachment_site")
    frame = site.attach_body(hand.body("hand"), "h_", "")  # fingers + hand mounted on flange

    w = arm.worldbody
    arm.visual.global_.offwidth = 640
    arm.visual.global_.offheight = 480

    # table
    w.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.35, 0.5, 0.02],
               pos=[0.55, 0, -0.02], rgba=[0.55, 0.45, 0.35, 1], friction=[1, 0.005, 0.0001])
    w.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.1],
               pos=[0, 0, -0.04], rgba=[0.8, 0.8, 0.8, 1])
    w.add_light(pos=[0.5, 0, 1.5], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8])
    w.add_light(pos=[0.5, -1, 1.0], dir=[0, 1, -0.6], diffuse=[0.4, 0.4, 0.4])

    # cube (free body)
    cube = w.add_body(name="cube", pos=[0.55, 0, CUBE_HALF])
    cube.add_freejoint(name="cube_free")
    cube.add_geom(name="cube_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[CUBE_HALF] * 3,
                  rgba=[0.85, 0.15, 0.15, 1], mass=0.05, friction=[1.5, 0.01, 0.001],
                  condim=4, solref=[0.01, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2])

    # goal marker (no collision)
    goal = w.add_body(name="goal", mocap=True, pos=[0.55, 0.2, 0.002])
    goal.add_geom(name="goal_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.03, 0.03, 0.002],
                  rgba=[0.2, 0.8, 0.2, 0.6], contype=0, conaffinity=0)

    # cameras: fixed front view and a wrist camera
    w.add_camera(name="front", pos=[1.25, 0.0, 0.6], xyaxes=[0, 1, 0, -0.45, 0, 0.9])
    w.add_camera(name="side", pos=[0.55, -1.0, 0.55], xyaxes=[1, 0, 0, 0, 0.45, 0.9])

    return arm.compile()


if __name__ == "__main__":
    m = build_model()
    print("nq", m.nq, "nv", m.nv, "nu", m.nu, "nbody", m.nbody)
    print([m.body(i).name for i in range(m.nbody)])
