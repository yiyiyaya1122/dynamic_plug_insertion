"""Screen one plane of station TCP positions using the RWA IK solver."""
import numpy as np

from rwa.task import analyze_poses


def station_reachability(robot, config, seed):
    mount = np.asarray(config["mount_xyz_m"], dtype=float)
    x = config["panel_x_m"] - config["tcp_standoff_m"]
    y = config["start_y_m"] + np.linspace(-.55, .55, 12)
    z = config["panel_z_m"] + np.linspace(-.24, .24, 7)
    world = np.array([(x, lateral, height) for height in z for lateral in y])
    report = analyze_poses(robot, {
        "points_m": (world-mount).tolist(),
        "quaternion_xyzw": config["tcp_quaternion_xyzw"],
        "seed_q": list(seed),
    })
    for point, row in zip(world, report["poses"]):
        row["world_point_m"] = point.tolist()
    report["plane_world_x_m"] = x
    report["robot_mount_xyz_m"] = mount.tolist()
    report["tcp_quaternion_xyzw"] = list(config["tcp_quaternion_xyzw"])
    return report


def draw_points(scene, report):
    import mujoco

    scene.ngeom = 0
    if report is None:
        return
    identity = np.eye(3).ravel()
    for row in report["poses"][:scene.maxgeom]:
        color = [.14, .88, .43, .73] if row["status"] == "pose_found" else [1., .48, .13, .73]
        mujoco.mjv_initGeom(
            scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([.007, .007, .007]), np.asarray(row["world_point_m"]), identity, np.asarray(color),
        )
        scene.ngeom += 1
