"""Offline model checks; no claim of hardware or collision validation."""

from hashlib import file_digest
import re
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from .model import load_urdf, pose
from .registry import ROOT, RobotSpec, load_spec, local_registry, names, read_spec


def validate_robot(name):
    try:
        return validate_spec(read_spec(name))
    except (TypeError, ValueError, OSError, yaml.YAMLError) as exc:
        return dict(robot=name, status="invalid_registry_entry", error=str(exc))


def validate_spec(spec):
    readiness = dict.fromkeys(
        (
            "kinematics",
            "velocity",
            "acceleration",
            "collision",
            "dynamics",
            "visualization",
        ),
        "unavailable",
    )
    report = dict(robot=spec.id, status="invalid_model", readiness=readiness)
    try:
        model, metadata = load_spec(spec)
        root = ET.parse(spec.path).getroot()
    except FileNotFoundError as exc:
        return dict(report, status="missing_assets", error=str(exc))
    except (ValueError, TypeError, OSError, ET.ParseError) as exc:
        return dict(report, error=str(exc))

    config = spec.config
    mesh_dir = ROOT / config["mesh_dir"] if config.get("mesh_dir") else None
    mesh_root = ROOT / config["mesh_root"] if config.get("mesh_root") else None
    meshes = []
    if config["format"] == "urdf":
        for node in root.iter("mesh"):
            ref = node.get("filename", "")
            candidates = []
            if ref.startswith("package://"):
                package, _, suffix = ref.removeprefix("package://").partition("/")
                if package and suffix and mesh_root:
                    candidates = [mesh_root / package / suffix, mesh_root / suffix]
                if package and suffix and mesh_dir:
                    candidates.append(mesh_dir / suffix.removeprefix("meshes/"))
            elif ref and "://" not in ref:
                candidates = [spec.path.parent / ref]
                if mesh_dir:
                    candidates.append(mesh_dir / ref)
            meshes.append(
                dict(
                    reference=ref,
                    resolved=next(
                        (str(path) for path in candidates if path.is_file()), None
                    ),
                )
            )
        geometry = dict(
            collision_elements=len(root.findall("link/collision")),
            inertial_elements=len(root.findall("link/inertial")),
        )
    else:
        compiler = root.find("compiler")
        directory = spec.path.parent / (
            compiler.get("meshdir", "") if compiler is not None else ""
        )
        for node in root.findall("asset/mesh"):
            if ref := node.get("file"):
                path = directory / ref
                meshes.append(
                    dict(reference=ref, resolved=str(path) if path.is_file() else None)
                )
        geometry = dict(
            geom_elements=len(root.findall(".//worldbody//geom")),
            inertial_elements=len(root.findall(".//worldbody//inertial")),
        )

    hashes = {}
    for mesh in meshes:
        resolved = mesh["resolved"]
        if resolved and resolved not in hashes:
            try:
                with open(resolved, "rb") as stream:
                    hashes[resolved] = file_digest(stream, "sha256").hexdigest()
            except OSError as exc:
                return dict(report, error=str(exc))
        mesh["sha256"] = hashes.get(resolved)

    lower, upper = model.limits.T
    jac_errors, ik_results = [], []
    for fraction in (0.37, 0.61):
        q = lower + fraction * (upper - lower)
        step = np.minimum(1e-6, 0.1 * (upper - lower))
        directions = np.diag(step)
        plus = model.forward_batch(q + directions)
        minus = model.forward_batch(q - directions)
        linear = (plus[:, :3, 3] - minus[:, :3, 3]) / (2 * step[:, None])
        angular = Rotation.from_matrix(
            plus[:, :3, :3] @ minus[:, :3, :3].transpose(0, 2, 1)
        ).as_rotvec() / (2 * step[:, None])
        error = float(
            np.max(np.abs(model.jacobian(q) - np.column_stack((linear, angular)).T))
        )
        jac_errors.append(error if np.isfinite(error) else None)
        seed = q + 0.01 * (upper - lower)
        ik_results.append(model.inverse_kinematics(model.forward_kinematics(q), seed))

    jacobian_ok = all(error is not None and error <= 1e-5 for error in jac_errors)
    ik_ok = all(row["status"] == "pose_found" for row in ik_results)
    if jacobian_ok and ik_ok:
        readiness["kinematics"] = "ready_for_model_screening"
        if metadata["velocity_limits_status"] == "available_in_model":
            readiness["velocity"] = "ready_with_model_limits_only"
    missing = any(mesh["resolved"] is None for mesh in meshes)
    if meshes and not missing:
        readiness["visualization"] = "mesh_files_resolved_render_not_validated"
    status = (
        "kinematics_check_failed"
        if not jacobian_ok or not ik_ok
        else ("missing_meshes" if missing else "model_checks_passed")
    )
    return dict(
        report,
        status=status,
        model=metadata,
        geometry=geometry,
        meshes=meshes,
        jacobian=dict(passed=jacobian_ok, max_abs_errors=jac_errors, tolerance=1e-5),
        fk_ik=dict(passed=ik_ok, seed="near_known_pose", results=ik_results),
        hardware_validated=False,
    )


def import_urdf(
    name,
    path,
    base,
    flange,
    xyz,
    quaternion,
    mesh_dir,
    manufacturer,
    model_name,
    source,
    license_,
):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.()-]*", name) or name in names():
        raise ValueError(f"Invalid or already registered robot ID: {name}")
    path = path.resolve(strict=True)
    model = load_urdf(path, base, flange, pose(xyz, quaternion), {})
    config = dict(
        schema_version=1,
        format="urdf",
        model=str(path),
        base=base,
        flange=flange,
        tool_xyz_m=xyz,
        tool_quaternion_xyzw=quaternion,
        expected_dof=len(model.limits),
        manufacturer=manufacturer,
        model_name=model_name or name,
        source=source,
        license=license_,
        model_status="local_unverified_hardware",
        parameter_sources=dict(
            position="imported_urdf", velocity="imported_urdf_if_present"
        ),
    )
    if mesh_dir is not None:
        if not mesh_dir.is_dir():
            raise ValueError(f"Not a mesh directory: {mesh_dir}")
        config["mesh_dir"] = str(mesh_dir.resolve())
    report = validate_spec(RobotSpec(name, config))
    if report["status"] != "model_checks_passed":
        missing = [
            mesh["reference"]
            for mesh in report.get("meshes", [])
            if not mesh["resolved"]
        ]
        detail = f": {', '.join(missing)}" if missing else ""
        raise ValueError(f"Import rejected: {report['status']}{detail}")
    target = local_registry() / f"{name}.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x") as stream:
        yaml.safe_dump(config, stream, sort_keys=False)
    return dict(report, registry_entry=str(target))
