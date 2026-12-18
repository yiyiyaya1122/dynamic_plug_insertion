"""Details of the roller line, open washers, and overhead service carriers."""

import numpy as np

from simulation.mujoco.line_scene import _box, _cylinder

STEEL = [.58, .62, .63, 1]
TRIM = [.15, .18, .19, 1]
PANEL = [.73, .72, .65, 1]
CORD_EXIT = np.array([.224, .156, .406])
BLUE = [.06, .58, .78, 1]


def washer_details(body, name, mujoco):
    white = [.84, .85, .83, 1]

    def box(label, size, pos, rgba):
        return _box(body, f"{name}_{label}", size, pos, rgba, mujoco)

    box("pallet", [.331, .339, .016], [0, 0, -.409], TRIM)
    for x in (-.245, .245):
        for y in (-.248, .248):
            box(f"foot_{x}_{y}", [.030, .030, .013], [x, y, -.385], TRIM)
    box("chassis", [.296, .294, .012], [0, 0, -.366], STEEL)
    for y in (-.292, .292):
        box(f"side_{y}", [.295, .008, .365], [0, y, .01], white)
        box(f"rim_{y}", [.305, .013, .009], [0, y, .383], STEEL)
        for x in (-.22, .20):
            box(f"stamped_rib_{x}_{y}", [.020, .002, .27], [x, y * 1.029, .015],
                [.76, .78, .78, 1])
    for x in (-.297, .297):
        box(f"wall_{x}", [.008, .284, .365], [x, 0, .01], white)
        box(f"top_edge_{x}", [.014, .295, .009], [x, 0, .383], STEEL)
    box("fascia", [.014, .295, .055], [.308, 0, .318], [.56, .59, .57, 1])
    box("control_glass", [.002, .084, .019], [.323, .149, .323], [.073, .10, .10, 1])
    for label, radius, half, x, rgba in (
        ("seal", .224, .010, .311, TRIM), ("door_rim", .218, .010, .321, white),
        ("door_gasket", .177, .006, .331, TRIM), ("door_glass", .165, .008, .332, [.095, .12, .13, 1]),
    ):
        _cylinder(body, f"{name}_{label}", radius, half, [x, 0, .014], rgba, mujoco)
    box("door_tape", [.006, .061, .012], [.338, -.190, .025], BLUE)
    box("job_tag", [.003, .043, .059], [.324, -.167, .325], BLUE)
    drum = _cylinder(body, f"{name}_drum", .242, .214, [.026, 0, .095], [.43, .50, .52, 1], mujoco)
    drum.material = "brushed_metal"
    for index, x in enumerate((-.168, .195)):
        lip = _cylinder(body, f"{name}_drum_rib_{index}", .246, .004, [x, 0, .095], STEEL, mujoco)
        lip.material = "brushed_metal"
    box("control_module", [.067, .073, .025], [-.218, -.191, .349], TRIM)
    for index in range(6):
        box(f"module_vent_{index}", [.030, .004, .002], [-.218, -.227 + .013 * index, .375], STEEL)
    box("loom_bridge", [.020, .143, .008], [-.263, .105, .361], TRIM)
    # Open top. The strap is below the free lead, never a cable anchor.
    box("retaining_strap", [.28, .014, .002], [0., -.003, .375], [.045, .053, .064, 1])
    for side in (-1, 1):
        box(f"strap_buckle_{side}", [.011, .020, .005], [side*.276, -.003, .375], TRIM)
        box(f"liner_{side}", [.256, .008, .112], [0, side*.27, .246], [.035, .16, .45, 1])
        box(f"rail_{side}", [.223, .009, .010], [0., side*.254, .277], TRIM)
        for j, x in enumerate(np.linspace(-.245, .245, 7)):
            rivet = _cylinder(body, f"{name}_rivet_{side}_{j}", .004, .001,
                              [x, side*.292, .393], TRIM, mujoco)
            rivet.quat = [1, 0, 0, 0]
    box("harness_socket", [.037, .021, .018], [-.254, -.09, .355], white)
    box("foam_pad", [.048, .048, .003], [.129, .129, .322], TRIM)
    for wire, colour in enumerate(([.18,.42,.78,1], [.88,.76,.11,1], white, [.39,.20,.16,1])):
        pts = [[-.26, -.104+.007*wire, .355], [-.265, -.128, .365+.005*wire],
               [-.268, -.215, .365+.005*wire], [-.248, -.248, .35+.005*wire]]
        for j, (u,v) in enumerate(zip(pts, pts[1:])):
            body.add_geom(name=f"{name}_loom_{wire}_{j}", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                          fromto=u+v, size=[.0022,0,0], density=0, contype=0, conaffinity=0, rgba=colour)
    box("cord_gland", [.011, .012, .015], [-CORD_EXIT[0], -CORD_EXIT[1], CORD_EXIT[2]], TRIM)


def upper_panel(body, name, rail_height, mujoco):
    def box(label, size, pos, rgba):
        return _box(body, f"{name}_{label}", size, pos, rgba, mujoco)

    box("housing", [.027, .173, .091], [.045, -.096, .059], PANEL)
    box("panel_edge", [.009, .173, .012], [.019, -.096, .157], PANEL)
    box("hanger", [.011, .052, .106], [.065, -.097, rail_height - .10], TRIM)
    box("hanger_crossbar", [.034, .075, .013], [.057, -.097, rail_height - .018], STEEL)
    box("screen_frame", [.006, .066, .050], [.012, -.178, .072], TRIM)
    box("screen", [.002, .061, .045], [.004, -.178, .072], [.04, .10, .18, 1])
    for row in range(6):
        box(f"readout_{row}", [.0005, .030, .00065], [.0015, -.204, .045 + .009 * row], [.34, .53, .64, 1])
    for col in range(2):
        for row in range(2):
            box(f"tile_{col}_{row}", [.0006, .011, .013],
                [.0014, -.153 + .026 * col, .058 + .029 * row], [.02, .50, .77, 1])
    for i, y in enumerate((-.061, 0.)):
        box(f"breaker_{i}", [.006, .013, .016], [.012, y, .098], [.79, .79, .74, 1])
        box(f"breaker_toggle_{i}", [.004, .009, .004], [.004, y, .098], TRIM)
    # Secondary two-pin outlet. Separate strips leave both slots open.
    for index, (y, half) in enumerate(((-.080, .006), (-.061, .0095), (-.042, .006))):
        box(f"aux_outlet_strip_{index}", [.002, half, .023], [-.0005, y, .008], [.83, .83, .78, 1])
    for z in (-.006, .022):
        box(f"aux_outlet_end_{z}", [.002, .0245, .009], [-.0005, -.061, z], [.83, .83, .78, 1])
    box("aux_cavity", [.001, .023, .022], [.010, -.061, .008], TRIM)
    box("scanner_cradle", [.020, .022, .057], [.044, .082, .065], TRIM)
    scanner = box("scanner_handle", [.012, .010, .033], [.024, .087, .071], [.095, .11, .11, 1])
    scanner.quat = [.9922, .1247, 0, 0]
    box("scanner_head", [.022, .022, .012], [.022, .087, .105], TRIM)
    box("scanner_led", [.001, .007, .004], [-.001, .087, .104], [.91, .16, .044, 1])
    box("status", [.002, .005, .004], [.015, .039, .094], [.06, .18, .12, 1])
    for index in range(7):
        box(f"fan_vent_{index}", [.014, .0008, .0011],
            [.045, -.269, .069 + .006 * index], TRIM)
