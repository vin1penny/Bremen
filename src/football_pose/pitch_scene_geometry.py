"""Camera-to-pitch orientation for a qualitative 3D viewer, not pose evaluation."""
import numpy as np


def camera_from_homography(homography, width, height, focal_length_px=None):
    """Decompose pixel->pitch-cm H using square pixels and a centred principal point.

    Optional focal length is in original-frame pixels. Otherwise estimate it from
    the orthogonality and equal norm of the first two rotation columns. Degenerate
    or inconsistent fits are rejected rather than inventing a camera orientation.
    """
    h = np.asarray(homography, dtype=float).reshape(3, 3)
    if not np.isfinite(h).all() or width <= 0 or height <= 0:
        raise ValueError("invalid_homography")
    try:
        ground_to_image = np.linalg.inv(np.diag([.01, .01, 1.]) @ h)
    except np.linalg.LinAlgError as error:
        raise ValueError("singular_homography") from error
    size = max(width, height)
    centre = np.array([[1 / size, 0, -width / (2 * size)],
                       [0, 1 / size, -height / (2 * size)], [0, 0, 1.]])
    g = centre @ ground_to_image
    g /= np.linalg.norm(g[:, :2])
    a, b = g[:, 0], g[:, 1]
    if focal_length_px is None:
        lhs = np.array([a[:2] @ b[:2], a[:2] @ a[:2] - b[:2] @ b[:2]])
        rhs = -np.array([a[2] * b[2], a[2] ** 2 - b[2] ** 2])
        if lhs @ lhs < 1e-14 or np.linalg.norm(rhs) < 1e-10:
            raise ValueError("focal_length_unobservable")
        inverse_f_squared = (lhs @ rhs) / (lhs @ lhs)
        if inverse_f_squared <= 0:
            raise ValueError("inconsistent_intrinsics")
        focal_length_px = size / np.sqrt(inverse_f_squared)
        mode = "estimated_focal_length"
    else:
        mode = "supplied_focal_length"
    if not np.isfinite(focal_length_px) or not .15 * size <= focal_length_px <= 20 * size:
        raise ValueError("focal_length_out_of_range")
    k = np.array([[focal_length_px, 0, width / 2], [0, focal_length_px, height / 2], [0, 0, 1.]])
    basis = np.linalg.solve(k, ground_to_image)
    a, b = basis[:, 0], basis[:, 1]
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    residual = max(abs(a @ b) / (na * nb), abs(na - nb) / max(na, nb))
    if not np.isfinite(residual) or residual > .12:
        raise ValueError("inconsistent_rotation_columns")
    # Check the same image rays against a physically valid, orthogonalized camera.
    pixels = np.array([[x, y, 1.] for x in np.linspace(0, width, 7)
                       for y in np.linspace(0, height, 7)])
    ground = pixels @ (np.diag([.01, .01, 1.]) @ h).T
    valid = np.abs(ground[:, 2]) > 1e-9
    ground[valid] /= ground[valid, 2:3]
    valid &= ((ground[:, 0] >= 0) & (ground[:, 0] <= 105)
              & (ground[:, 1] >= 0) & (ground[:, 1] <= 68))
    ground, pixels = ground[valid], pixels[valid]
    if len(ground) < 4:
        raise ValueError("insufficient_visible_pitch_for_camera_check")
    for sign in (1., -1.):
        scaled = basis * (sign * 2 / (na + nb))
        r1, r2, t = scaled[:, 0], scaled[:, 1], scaled[:, 2]
        u, _, vt = np.linalg.svd(np.column_stack([r1, r2, np.cross(r1, r2)]))
        r = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
        camera_position = -r.T @ t
        camera_points = ground[:, :2] @ r[:, :2].T + t
        if camera_position[2] <= 0 or np.any(camera_points[:, 2] <= 1e-6):
            continue
        reprojection = camera_points @ k.T
        reprojection = reprojection[:, :2] / reprojection[:, 2:3]
        error = np.linalg.norm(reprojection - pixels[:, :2], axis=1)
        if np.median(error) > .025 * size or np.max(error) > .1 * size:
            raise ValueError("camera_reprojection_check_failed")
        return {"camera_to_pitch": r.T.tolist(), "camera_position_m": camera_position.tolist(),
                "focal_length_px": float(focal_length_px), "mode": mode,
                "rotation_residual": float(residual), "median_reprojection_px": float(np.median(error))}
    raise ValueError("no_above_pitch_camera_with_positive_depth")


def place_skeleton(joints_camera, camera_to_pitch, anchor, anchor_joints=(3, 6)):
    """Rotate relative vectors; centre feet over the anchor, lowest foot on z=0.

    This removes global jump height by design. The translation is only a display
    convention; relative joint geometry and bone lengths remain unchanged.
    """
    xyz = np.asarray(joints_camera, dtype=float)
    rotation = np.asarray(camera_to_pitch, dtype=float)
    if xyz.shape != (17, 3) or not np.isfinite(xyz).all() or not np.isfinite(anchor).all():
        raise ValueError("invalid_skeleton")
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(rotation), 1):
        raise ValueError("invalid_camera_rotation")
    world = xyz @ rotation.T
    feet = world[[3, 6]]
    translation = np.array([anchor[0], anchor[1], 0.]) - np.r_[world[list(anchor_joints), :2].mean(axis=0), feet[:, 2].min()]
    return world + translation
