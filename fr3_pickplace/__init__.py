# Create an OpenGL context before anything else (torch in particular) is imported. On Windows,
# importing torch first makes MuJoCo render slightly different pixels (mean abs diff about 0.7 of
# 255), which an image policy trained on demos rendered without torch picks up as a large error.
try:
    import mujoco
    mujoco.Renderer(mujoco.MjModel.from_xml_string("<mujoco/>"), 8, 8).close()
except Exception:
    pass
