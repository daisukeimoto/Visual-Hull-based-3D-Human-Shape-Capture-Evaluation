# -*- coding: utf-8 -*-
from PIL import Image
import numpy as np
import os
import mcubes

# ============================================================
# Settings
# ============================================================
N = 28
DirCalib = u'./Calibration'
DirImg = u'.'

# ------------------------------------------------------------
# Voxel size [m]
# ------------------------------------------------------------
voxel_size = np.array(
    [0.004, 0.004, 0.004],
    dtype=np.float32
)

# ------------------------------------------------------------
# Reconstruction range [m]
#
# IMPORTANT:
# x -> axis 0
# y -> axis 1
# z -> axis 2
# ------------------------------------------------------------
xlim = [-1.5, 1.5]
ylim = [-1.5, 1.5]
zlim = [-0.1, 2.0]

# ------------------------------------------------------------
# Chunk size
# ------------------------------------------------------------
CHUNK_SIZE = 2_000_000


# ============================================================
# Camera projection matrices
# ============================================================
M = []
for n in range(N):

    cam_name = f'Cam{n+1:02d}'

    calib_dir = os.path.join(
        DirCalib,
        cam_name + '_Calibration'
    )

    # Intrinsic matrix
    K = np.loadtxt(
        os.path.join(
            calib_dir,
            'CIM.txt'
        ),
        delimiter=','
    ).astype(np.float32)

    # Principal point correction
    K[0, 2] += (1280 - 1) / 2.0
    K[1, 2] += (720 - 1) / 2.0

    # Rotation
    R = np.loadtxt(
        os.path.join(
            calib_dir,
            'Rot.txt'
        ),
        delimiter=','
    ).astype(np.float32)

    # Translation
    t = np.loadtxt(
        os.path.join(
            calib_dir,
            'Trans.txt'
        ),
        delimiter=','
    ).astype(np.float32).reshape(3, 1)

    # Projection matrix
    P = K @ np.concatenate(
        [R, t],
        axis=1
    )

    M.append(P)

M = np.asarray(M, dtype=np.float32)

print("Projection matrix shape:", M.shape)


# ============================================================
# Load silhouettes
# ============================================================
silhouettes = []
for i in range(N):
    path = os.path.join(
        DirImg,
        'silhouette',
        f'Cam{i+1:02d}_画像.png'
    )

    img = Image.open(path).convert('L')

    # Boolean silhouette
    silhouette = (
        np.asarray(img) > 127
    )

    silhouettes.append(silhouette)

print(
    "Silhouette image size:",
    silhouettes[0].shape
)


# ============================================================
# Create voxel dimensions
# ============================================================
nx = int(
    np.floor(
        (xlim[1] - xlim[0])
        / voxel_size[0]
    )
) + 1

ny = int(
    np.floor(
        (ylim[1] - ylim[0])
        / voxel_size[1]
    )
) + 1

nz = int(
    np.floor(
        (zlim[1] - zlim[0])
        / voxel_size[2]
    )
) + 1

print()
print("Voxel dimensions")
print("----------------")
print("nx =", nx)
print("ny =", ny)
print("nz =", nz)

total_voxels = nx * ny * nz

print(
    "Total voxels = {:,}".format(
        total_voxels
    )
)

# ============================================================
# Visual Hull reconstruction
# ============================================================
def compute_visual_hull(
    M,
    silhouettes,
    xlim,
    ylim,
    zlim,
    voxel_size,
    nx,
    ny,
    nz,
    chunk_size=2_000_000
):
    total = nx * ny * nz
    # --------------------------------------------------------
    # IMPORTANT
    #
    # Flattened index corresponds to:
    #
    # index = (x * ny + y) * nz + z
    #
    # Therefore:
    #
    # axis 0 = X
    # axis 1 = Y
    # axis 2 = Z
    # --------------------------------------------------------

    valid = np.ones(
        total,
        dtype=np.bool_
    )

    for cam_idx in range(len(M)):

        print(
            f"\nCamera "
            f"{cam_idx + 1}/{len(M)}"
        )

        P = M[cam_idx]

        sil = silhouettes[cam_idx]

        image_h, image_w = sil.shape

        # ----------------------------------------------------
        # Process voxels by chunks
        # ----------------------------------------------------
        for start in range(
            0,
            total,
            chunk_size
        ):

            end = min(
                start + chunk_size,
                total
            )

            indices = np.arange(
                start,
                end,
                dtype=np.int64
            )

            # ------------------------------------------------
            # Only process currently valid voxels
            # ------------------------------------------------
            alive = valid[
                start:end
            ]

            if not np.any(alive):
                continue

            local_indices = indices[
                alive
            ]

            # ------------------------------------------------
            # Convert flat index to X/Y/Z indices
            #
            # index = (x * ny + y) * nz + z
            # ------------------------------------------------
            x_idx = (
                local_indices
                // (ny * nz)
            )

            remainder = (
                local_indices
                % (ny * nz)
            )

            y_idx = (
                remainder
                // nz
            )

            z_idx = (
                remainder
                % nz
            )

            # ------------------------------------------------
            # Convert voxel indices to WORLD coordinates
            #
            # NO axis reversal
            # NO rotation
            # ------------------------------------------------
            X = (
                xlim[0]
                + x_idx.astype(np.float32)
                * voxel_size[0]
            )

            Y = (
                ylim[0]
                + y_idx.astype(np.float32)
                * voxel_size[1]
            )

            Z = (
                zlim[0]
                + z_idx.astype(np.float32)
                * voxel_size[2]
            )

            # ------------------------------------------------
            # Homogeneous coordinates
            # ------------------------------------------------
            points3D = np.empty(
                (4, len(X)),
                dtype=np.float32
            )

            points3D[0] = X
            points3D[1] = Y
            points3D[2] = Z
            points3D[3] = 1.0

            # ------------------------------------------------
            # Project
            # ------------------------------------------------
            projected = P @ points3D

            depth = projected[2]

            valid_depth = (
                depth > 1e-8
            )

            u = np.zeros(
                len(X),
                dtype=np.int32
            )

            v = np.zeros(
                len(X),
                dtype=np.int32
            )

            u[valid_depth] = np.rint(
                projected[0, valid_depth]
                / depth[valid_depth]
            ).astype(np.int32)

            v[valid_depth] = np.rint(
                projected[1, valid_depth]
                / depth[valid_depth]
            ).astype(np.int32)

            # ------------------------------------------------
            # Check image bounds
            # ------------------------------------------------
            valid_image = (
                valid_depth
                &
                (u >= 0)
                &
                (u < image_w)
                &
                (v >= 0)
                &
                (v < image_h)
            )

            # ------------------------------------------------
            # Check silhouette
            # ------------------------------------------------
            inside = np.zeros(
                len(X),
                dtype=np.bool_
            )

            valid_indices = np.where(
                valid_image
            )[0]

            if len(valid_indices) > 0:

                inside[
                    valid_indices
                ] = sil[
                    v[valid_indices],
                    u[valid_indices]
                ]

            # ------------------------------------------------
            # Update valid voxels
            # ------------------------------------------------
            valid[
                local_indices
            ] = inside

        remaining = np.count_nonzero(
            valid
        )

        print(
            "Remaining voxels:",
            f"{remaining:,}"
        )

        # ----------------------------------------------------
        # Early termination
        # ----------------------------------------------------
        if remaining == 0:

            raise RuntimeError(
                "Visual Hull became empty."
            )

    # ========================================================
    # IMPORTANT:
    #
    # Reshape directly to
    #
    # (X, Y, Z)
    #
    # NOT (Z, Y, X)
    # ========================================================
    volume = valid.reshape(
        (nx, ny, nz)
    )

    return volume


# ============================================================
# Run Visual Hull
# ============================================================
voxel3D = compute_visual_hull(
    M,
    silhouettes,
    xlim,
    ylim,
    zlim,
    voxel_size,
    nx,
    ny,
    nz,
    CHUNK_SIZE
)

# ============================================================
# Crop empty region
# ============================================================
def crop_volume(
    volume
):
    coords = np.where(
        volume
    )

    if len(coords[0]) == 0:

        raise RuntimeError(
            "Visual Hull is empty."
        )

    xmin_idx = coords[0].min()
    xmax_idx = coords[0].max()

    ymin_idx = coords[1].min()
    ymax_idx = coords[1].max()

    zmin_idx = coords[2].min()
    zmax_idx = coords[2].max()

    cropped = volume[
        xmin_idx:xmax_idx + 1,
        ymin_idx:ymax_idx + 1,
        zmin_idx:zmax_idx + 1
    ]

    return (
        cropped,
        xmin_idx,
        ymin_idx,
        zmin_idx
    )

voxel3D_crop, xmin_idx, ymin_idx, zmin_idx = (
    crop_volume(voxel3D)
)

print()
print(
    "Cropped voxel volume:",
    voxel3D_crop.shape
)

# ============================================================
# Marching Cubes
# ============================================================
voxel3D_mc = voxel3D_crop.astype(
    np.uint8
)

vertices, triangles = (
    mcubes.marching_cubes(
        voxel3D_mc,
        0.5
    )
)


# ============================================================
# Convert Marching Cubes coordinates
# back to WORLD coordinates
# ============================================================
# ------------------------------------------------------------
# IMPORTANT:
#
# vertices[:,0] = X
# vertices[:,1] = Y
# vertices[:,2] = Z
#
# because volume = (X,Y,Z)
# ------------------------------------------------------------
vertices[:, 0] = (
    xlim[0]
    + (
        vertices[:, 0]
        + xmin_idx
    )
    * voxel_size[0]
)

vertices[:, 1] = (
    ylim[0]
    + (
        vertices[:, 1]
        + ymin_idx
    )
    * voxel_size[1]
)

vertices[:, 2] = (
    zlim[0]
    + (
        vertices[:, 2]
        + zmin_idx
    )
    * voxel_size[2]
)

# ============================================================
# Export
# ============================================================
#mcubes.export_mesh(
#    vertices,
#    triangles,
#    "Model3D.dae",
#    "Model3D"
#)
def save_obj_numpy(obj_path, vertices, faces):
    """
    Save vertices and faces as an OBJ file.

    Parameters
    ----------
    obj_path : str
        Output OBJ file path.

    vertices : np.ndarray
        Shape: (N, 3)
        Vertex coordinates.

    faces : np.ndarray
        Shape: (M, 3) or (M, K)
        Face indices.
        Indices are assumed to be 0-based, as in the load_obj_numpy() function.
    """
    vertices = np.asarray(vertices)
    faces = np.asarray(faces)
    # Check dimensions
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(
            f"vertices must have shape (N, 3), "
            f"but got {vertices.shape}"
        )
    if faces.ndim != 2:
        raise ValueError(
            f"faces must have shape (M, K), "
            f"but got {faces.shape}"
        )

    with open(obj_path, "w") as f:
        # --------------------------------------------------
        # Vertices
        # --------------------------------------------------
        for v in vertices:
            f.write(
                f"v {v[0]:.8f} {v[1]:.8f} {v[2]:.8f}\n"
            )
        # --------------------------------------------------
        # Faces
        # --------------------------------------------------
        for face in faces:
            # OBJ uses 1-based indexing
            indices = [
                str(int(idx) + 1)
                for idx in face
            ]
            f.write(
                "f " + " ".join(indices) + "\n"
            )
save_obj_numpy("Model3D.obj", vertices, triangles)

print()
print("================================")
print("Visual Hull reconstruction done")
print("================================")
print(
    "Vertices:",
    len(vertices)
)
print(
    "Triangles:",
    len(triangles)
)
print(
    "X range:",
    vertices[:, 0].min(),
    "~",
    vertices[:, 0].max()
)
print(
    "Y range:",
    vertices[:, 1].min(),
    "~",
    vertices[:, 1].max()
)
print(
    "Z range:",
    vertices[:, 2].min(),
    "~",
    vertices[:, 2].max()
)