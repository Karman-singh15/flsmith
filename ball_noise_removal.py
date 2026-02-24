import open3d as o3d
import numpy as np

def remove_bottom_extension(
    pcd,
    voxel_size=0.002,
    outlier_neighbors=30,
    outlier_std=2.0,
    bins=300,
    density_threshold_ratio=0.15
):
    if pcd.is_empty():
        raise RuntimeError("Input point cloud is empty")

    # -------------------------------
    # Light denoising
    # -------------------------------
    pcd, _ = pcd.remove_statistical_outlier(
        nb_neighbors=outlier_neighbors,
        std_ratio=outlier_std
    )

    pcd = pcd.voxel_down_sample(voxel_size)
    points = np.asarray(pcd.points)

    # -------------------------------
    # PCA: dominant axis
    # -------------------------------
    centroid = points.mean(axis=0)
    centered = points - centroid

    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, np.argmax(eigvals)]
    axis /= np.linalg.norm(axis)

    # -------------------------------
    # Project onto axis
    # -------------------------------
    projections = centered @ axis

    # -------------------------------
    # Histogram along axis
    # -------------------------------
    hist, edges = np.histogram(projections, bins=bins)
    hist = hist.astype(float)

    # Normalize
    hist /= hist.max()

    # Dense bins mask
    dense = hist > density_threshold_ratio

    # -------------------------------
    # Find longest contiguous dense segment
    # -------------------------------
    best_len = 0
    best_segment = None

    i = 0
    while i < len(dense):
        if dense[i]:
            start = i
            while i < len(dense) and dense[i]:
                i += 1
            end = i
            seg_len = end - start
            if seg_len > best_len:
                best_len = seg_len
                best_segment = (start, end)
        else:
            i += 1

    if best_segment is None:
        raise RuntimeError("Failed to detect main mill body")

    cut_min = edges[best_segment[0]]
    cut_max = edges[best_segment[1]]

    # -------------------------------
    # Keep ONLY the main body
    # -------------------------------
    mask = (projections >= cut_min) & (projections <= cut_max)
    cleaned_points = points[mask]

    clean_pcd = o3d.geometry.PointCloud()
    clean_pcd.points = o3d.utility.Vector3dVector(cleaned_points)

    return clean_pcd