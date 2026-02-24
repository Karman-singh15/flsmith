from pathlib import Path
import json
import numpy as np
import open3d as o3d
from tqdm import tqdm
import argparse
from typing import Dict, Any, List


def load_point_cloud(ply_path: Path) -> np.ndarray:
    pcd = o3d.io.read_point_cloud(str(ply_path))
    pts = np.asarray(pcd.points)
    return pts


def compute_features(points: np.ndarray, axial_bins: int = 10, voxel_bins: int = 5) -> Dict[str, Any]:
    # ensure Nx3
    if points.size == 0:
        raise ValueError("Empty point cloud")

    pts = points.astype(float)
    centroid = pts.mean(axis=0)
    pts_centered = pts - centroid

    # PCA via covariance
    cov = np.cov(pts_centered, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # sort descending
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    dominant_axis = eigvecs[:, 0]
    # avoid negative ambiguity
    dominant_axis = dominant_axis / np.linalg.norm(dominant_axis)

    # projections along main axis
    projections = pts_centered.dot(dominant_axis)
    axial_min, axial_max = projections.min(), projections.max()
    axial_length = float(axial_max - axial_min)

    # radial distances to main axis
    proj_points = np.outer(projections, dominant_axis)
    radial_vecs = pts_centered - proj_points
    radial_dists = np.linalg.norm(radial_vecs, axis=1)

    # cylinder radius estimate (robust)
    est_radius = float(np.percentile(radial_dists, 95))
    diameter = 2.0 * est_radius if est_radius > 0 else 0.0

    dominant_axis_ratio = float(eigvals[0] / eigvals[1]) if eigvals[1] > 0 else float('inf')

    radial_mean = float(radial_dists.mean())
    radial_std = float(radial_dists.std())
    radial_cv = float(radial_std / radial_mean) if radial_mean != 0 else 0.0

    interior_density_ratio = float((radial_dists < (0.5 * est_radius)).sum() / len(radial_dists))

    # axial density distribution histogram (normalized)
    counts, edges = np.histogram(projections, bins=axial_bins, range=(axial_min, axial_max))
    axial_hist = (counts / counts.sum()).astype(float).tolist()

    # voxel occupancy histogram (optional shape descriptor)
    # normalize to bounding box in each axis
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    # prevent zero-size
    spans = np.where(maxs - mins <= 0, 1e-6, maxs - mins)
    norm_pts = (pts - mins) / spans
    bins = [voxel_bins, voxel_bins, voxel_bins]
    H, _ = np.histogramdd(norm_pts, bins=bins, range=((0, 1), (0, 1), (0, 1)))
    voxel_hist = (H.flatten() / H.sum()).astype(float).tolist()

    features = {
        "pca_eigvals": eigvals.tolist(),
        "dominant_axis_ratio": dominant_axis_ratio,
        "axial_length": axial_length,
        "estimated_radius": est_radius,
        "diameter": diameter,
        "aspect_ratio": (axial_length / diameter) if diameter > 0 else 0.0,
        "radial_mean": radial_mean,
        "radial_std": radial_std,
        "radial_cv": radial_cv,
        "interior_density_ratio": interior_density_ratio,
        "axial_hist": axial_hist,
        "voxel_hist": voxel_hist,
    }

    return features


def features_to_vector(f: Dict[str, Any]) -> np.ndarray:
    # Convert selected scalar features + histograms to a flat numeric vector
    vec = []
    vec.append(f.get("dominant_axis_ratio", 0.0))
    vec.append(f.get("axial_length", 0.0))
    vec.append(f.get("estimated_radius", 0.0))
    vec.append(f.get("aspect_ratio", 0.0))
    vec.append(f.get("radial_mean", 0.0))
    vec.append(f.get("radial_std", 0.0))
    vec.append(f.get("radial_cv", 0.0))
    vec.append(f.get("interior_density_ratio", 0.0))
    vec.extend(f.get("axial_hist", []))
    vec.extend(f.get("voxel_hist", []))
    return np.array(vec, dtype=float)


def build_database(folder: Path, out_json: Path) -> List[Dict[str, Any]]:
    folder = Path(folder)
    entries = []
    ply_files = sorted([p for p in folder.glob("*.ply")])
    for p in tqdm(ply_files, desc="Computing features"):
        try:
            pts = load_point_cloud(p)
            feats = compute_features(pts)
            entry = {"label": p.stem, "file": str(p.name), "features": feats}
            entries.append(entry)
        except Exception as e:
            print(f"Failed to process {p}: {e}")

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(entries, fh, indent=2)
    return entries


def load_database(db_path: Path) -> List[Dict[str, Any]]:
    with open(db_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def classify_scan(scan_path: Path, db: List[Dict[str, Any]]) -> Dict[str, Any]:

    pts = load_point_cloud(scan_path)
    feats = compute_features(pts)
    qv = features_to_vector(feats)

    db_vecs = []
    labels = []

    for e in db:
        labels.append(e.get("label", e.get("file", "unknown")))
        db_vecs.append(features_to_vector(e["features"]))

    if len(db_vecs) == 0:
        return {"label": "unknown", "score": None, "match": None}

    db_vecs = np.vstack(db_vecs)

    # Normalize
    all_vecs = np.vstack([db_vecs, qv])
    max_per_dim = np.max(np.abs(all_vecs), axis=0)
    max_per_dim[max_per_dim == 0] = 1.0

    db_norm = db_vecs / max_per_dim
    qv_norm = qv / max_per_dim

    dists = np.linalg.norm(db_norm - qv_norm, axis=1)

    best_idx = int(np.argmin(dists))
    best_dist = float(dists[best_idx])

    return {
        "label": labels[best_idx],
        "score": best_dist,
        "match": db[best_idx]
    }


def simplify_label(label: str) -> str:
    """Map a raw DB label or filename to a short known class name when possible.

    This uses simple substring matching for common keywords used in this dataset.
    If no keyword matches, return the original label.
    """
    if not label:
        return "unknown"
    s = label.lower()
    keywords = [
        "ball",
        "escondia",
        "auragold",
        "mmi",
        "mvv",
        "vale",
        "manto",
        "ero",
        "cerro",
        "Novo",
        "sd"
    ]
    for kw in keywords:
        if kw in s:
            return kw
    # fallback: try common short tokens separated by non-alnum
    import re
    tokens = re.split(r"[^a-z0-9]+", s)
    for t in tokens:
        if len(t) >= 3 and t.isalpha():
            # return first reasonable token that isn't just numeric
            return t
    return label


def main(file_path: str = None) -> str:
    """If `file_path` is provided, classify that .ply against the default DB and return a short name.

    Otherwise behave as the original CLI (build-db / classify subcommands).
    """
    # Programmatic call path: classify a single file using default DB
    if file_path is not None:
        db_path = Path("output/features_db.json")
        if not db_path.exists():
            raise FileNotFoundError(f"Database not found at {db_path}. Run build-db first.")
        db = load_database(db_path)
        res = classify_scan(Path(file_path), db, threshold=0.2)
        label = res.get("label", "unknown")
        # If classified as unknown, keep unknown
        if label == "unknown":
            print("unknown")
            return "unknown"
        short = simplify_label(label)
        print(short)
        return short

    # CLI path (unchanged behaviour)
    parser = argparse.ArgumentParser(description="Geometry-based point cloud similarity classifier")
    sub = parser.add_subparsers(dest="cmd")

    b = sub.add_parser("build-db", help="Compute features for all .ply files and save database JSON")
    b.add_argument("--folder", type=str, default="output/converted_scans")
    b.add_argument("--out", type=str, default="output/features_db.json")

    c = sub.add_parser("classify", help="Classify a single .ply against a database JSON")
    c.add_argument("--file", type=str, required=True)
    c.add_argument("--db", type=str, default="output/features_db.json")
    c.add_argument("--threshold", type=float, default=0.2)

    args = parser.parse_args()
    if args.cmd == "build-db":
        folder = Path(args.folder)
        out = Path(args.out)
        entries = build_database(folder, out)
        print(f"Wrote database with {len(entries)} entries to {out}")
    elif args.cmd == "classify":
        db = load_database(Path(args.db))
        res = classify_scan(Path(args.file), db, threshold=args.threshold)
        # Print a short, user-friendly name (or unknown)
        if res.get("label") == "unknown":
            print("unknown")
            return "unknown"
        short = simplify_label(res.get("label"))
        print(short)
        return short
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
