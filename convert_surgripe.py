import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import trimesh
import yaml
from scipy.spatial.distance import pdist


# The BOP scene IDs are stable and distinct within each split.
SPLITS = (
    ("LND_TRAIN", "TRAIN", "train", 1, 1, "LND"),
    ("MFB_TRAIN", "TRAIN", "train", 2, 2, "MFB"),
    ("LND_TEST", "TEST", "test", 1, 1, "LND"),
    ("LND_TEST_occ", "TEST_occ", "test", 2, 1, "LND"),
    ("MBF_TEST", "TEST", "test", 3, 2, "MFB"),
    ("MBF_TEST_occ", "TEST_occ", "test", 4, 2, "MFB"),
)


def source_for(root: Path, top: str, inner: str) -> Optional[Path]:
    """Resolve MFB/MBF spelling variants in downloaded SurgRIPE releases."""
    candidates = [root / top / inner]
    if top.startswith("MFB"):
        candidates.append(root / top.replace("MFB", "MBF", 1) / inner)
    elif top.startswith("MBF"):
        candidates.append(root / top.replace("MBF", "MFB", 1) / inner)
    found = [p for p in candidates if p.is_dir()]
    if len(found) > 1:
        raise ValueError(f"Both MFB and MBF variants exist for {top}: {found}")
    return found[0] if found else None


def numeric_files(folder: Path, suffix: str) -> Dict[str, Path]:
    files = {}
    for path in folder.glob(f"*{suffix}"):
        stem = path.stem
        if not stem.isdigit():
            raise ValueError(f"Expected numeric frame filename, got {path}")
        if stem in files:
            raise ValueError(f"Duplicate frame ID {stem} in {folder}")
        files[stem] = path
    return files


def validate_split(source: Path) -> Tuple[Dict[str, Path], Dict[str, Path], Dict[str, Path], np.ndarray]:
    required = [source / name for name in ("image", "mask", "pose")]
    for folder in required:
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing input directory: {folder}")
    config_path = source / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing camera config: {config_path}")

    images = numeric_files(source / "image", ".png")
    masks = numeric_files(source / "mask", ".png")
    poses = numeric_files(source / "pose", ".npy")
    if not images or set(images) != set(masks) or set(images) != set(poses):
        raise ValueError(f"Image, mask, and pose IDs must match and be non-empty in {source}")

    config = yaml.safe_load(config_path.read_text())
    try:
        K = np.asarray(config["cam"]["camera_matrix"]["data"], dtype=np.float64).reshape(3, 3)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Could not read a 3x3 camera matrix from {config_path}") from exc
    if not np.isfinite(K).all() or abs(np.linalg.det(K)) < 1e-12:
        raise ValueError(f"Invalid camera matrix in {config_path}")
    return images, masks, poses, K


def load_mesh(source: Path) -> trimesh.Trimesh:
    path = source / "joint.stl"
    if not path.is_file():
        raise FileNotFoundError(f"Missing instrument mesh: {path}")
    mesh = trimesh.load_mesh(str(path), force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError(f"Empty or invalid mesh: {path}")
    return mesh


def model_info(mesh: trimesh.Trimesh) -> dict:
    hull = mesh.convex_hull
    diameter = float(pdist(hull.vertices).max())
    bounds = mesh.bounds
    return {
        "diameter": diameter,
        "min_x": float(bounds[0, 0]), "min_y": float(bounds[0, 1]), "min_z": float(bounds[0, 2]),
        "size_x": float(bounds[1, 0] - bounds[0, 0]),
        "size_y": float(bounds[1, 1] - bounds[0, 1]),
        "size_z": float(bounds[1, 2] - bounds[0, 2]),
        # A 180-degree rotation around the model-frame y-axis through its
        # origin. BOP stores each discrete 4x4 transform row-major.
        "symmetries_discrete": [[
            -1.0, 0.0, 0.0, 0.0,
             0.0, 1.0, 0.0, 0.0,
             0.0, 0.0, -1.0, 0.0,
             0.0, 0.0, 0.0, 1.0,
        ]],
        "symmetries_continuous": [],
    }


def full_silhouette(mesh: trimesh.Trimesh, pose: np.ndarray, K: np.ndarray,
                    image_shape: Tuple[int, int]) -> np.ndarray:
    """Rasterize projected mesh triangles to estimate the amodal silhouette."""
    h, w = image_shape
    if np.any((pose[:, :3] @ mesh.vertices.T + pose[:, 3:4])[2] <= 0):
        # The supported SurgRIPE clips keep the instrument in front of camera.
        # Avoid silently generating invalid projections for other inputs.
        raise ValueError("Mesh has vertices behind the camera; cannot form an amodal silhouette")
    rvec, _ = cv2.Rodrigues(pose[:, :3])
    projected, _ = cv2.projectPoints(mesh.vertices.astype(np.float64), rvec,
                                     pose[:, 3].reshape(3, 1), K, None)
    triangles = np.rint(projected.reshape(-1, 2)[mesh.faces]).astype(np.int32)
    silhouette = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(silhouette, list(triangles), 255)
    return silhouette


def save_point_ply(path: Path, points: np.ndarray) -> None:
    """Save XYZ point samples in a PLY format readable by trimesh."""
    cloud = trimesh.PointCloud(np.asarray(points, dtype=np.float32))
    cloud.export(str(path), file_type="ply")


def convert_split(source: Path, output_root: Path, split: str, scene_id: int,
                  obj_id: int, instrument: str, K: np.ndarray, mesh: trimesh.Trimesh,
                  detections: List[Tuple[int, int, int, List[float]]]) -> int:
    images, masks, poses, split_K = validate_split(source)
    if not np.allclose(K, split_K, rtol=0, atol=1e-6):
        raise ValueError(f"Camera intrinsics for {source} differ from other {instrument} frames")

    scene_dir = output_root / split / f"{scene_id:06d}"
    rgb_dir, mask_dir = scene_dir / "rgb", scene_dir / "mask_visib"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    scene_camera, scene_gt, scene_gt_info = {}, {}, {}

    for stem in sorted(images, key=int):
        image_id = f"{int(stem):06d}"
        image_key = str(int(stem))
        image = cv2.imread(str(images[stem]), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(masks[stem]), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise ValueError(f"Could not read frame {stem} from {source}")
        if image.shape[:2] != mask.shape:
            raise ValueError(f"RGB/mask size mismatch for {source}, frame {stem}")
        mask = np.where(mask > 0, 255, 0).astype(np.uint8)
        if not np.count_nonzero(mask):
            raise ValueError(f"Empty mask in {masks[stem]}")

        pose = np.asarray(np.load(poses[stem], allow_pickle=False), dtype=np.float64)
        if pose.shape != (3, 4) or not np.isfinite(pose).all():
            raise ValueError(f"Expected a finite 3x4 pose in {poses[stem]}")
        amodal_mask = full_silhouette(mesh, pose, split_K, mask.shape)
        visible_mask = cv2.bitwise_and(mask, amodal_mask)
        px_count = int(np.count_nonzero(visible_mask))
        px_count_all = int(np.count_nonzero(amodal_mask))
        if px_count == 0 or px_count_all == 0:
            raise ValueError(f"Pose-projected mesh does not overlap the mask for {source}, frame {stem}")
        x, y, width, height = cv2.boundingRect(visible_mask)
        x_obj, y_obj, width_obj, height_obj = cv2.boundingRect(amodal_mask)

        rgb_path = rgb_dir / f"{image_id}.png"
        # Copy rather than symlink so the converted dataset remains portable.
        if not cv2.imwrite(str(rgb_path), image):
            raise OSError(f"Could not write {rgb_path}")
        if not cv2.imwrite(str(mask_dir / f"{image_id}_000000.png"), visible_mask):
            raise OSError(f"Could not write mask for {source}, frame {stem}")

        # BOP keys are numeric IDs; unpadded strings also match this repo's
        # DetectorCropDataset lookup (`str(view_id)`). Filenames stay padded.
        scene_camera[image_key] = {"cam_K": split_K.reshape(-1).tolist()}
        scene_gt[image_key] = [{
            "obj_id": obj_id,
            "cam_R_m2c": pose[:, :3].reshape(-1).tolist(),
            "cam_t_m2c": pose[:, 3].tolist(),
        }]
        scene_gt_info[image_key] = [{
            "bbox_obj": [x_obj, y_obj, width_obj, height_obj],
            "bbox_visib": [x, y, width, height],
            "visib_fract": min(1.0, px_count / px_count_all),
            "px_count_visib": px_count,
            "px_count_all": px_count_all,
        }]

        if split == "test":
            # SurfSurg6D's inference loader expects xyxy detection boxes.
            detections.append((scene_id, int(image_id), obj_id,
                               [float(x), float(y), float(x + width), float(y + height)]))

    for filename, content in (("scene_camera.json", scene_camera),
                              ("scene_gt.json", scene_gt),
                              ("scene_gt_info.json", scene_gt_info)):
        (scene_dir / filename).write_text(json.dumps(content, indent=2) + "\n")
    print(f"{split}/{scene_id:06d}: {len(images)} {instrument} frames from {source}")
    return len(images)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a downloaded SurgRIPE release into one BOP-style SurfSurg6D dataset."
    )
    parser.add_argument("surgripe_root", type=Path,
                        help="Downloaded SurgRIPE folder containing LND_TRAIN, LND_TEST, etc.")
    parser.add_argument("--data-root", type=Path, default=Path("data"),
                        help="SurfSurg6D data directory (default: ./data)")
    parser.add_argument("--dataset-name", default="surgripe",
                        help="Output dataset name (default: surgripe)")
    parser.add_argument("--n-surface-samples", type=int, default=50000,
                        help="Uniform surface points written for each object (default: 50000)")
    parser.add_argument("--no-surface-samples", action="store_true",
                        help="Skip inference point/normal files")
    parser.add_argument("--no-test-detections", action="store_true",
                        help="Do not write GT-mask-derived test boxes for inference")
    args = parser.parse_args()

    source_root = args.surgripe_root.expanduser().resolve()
    data_root = args.data_root.expanduser().resolve()
    dataset_name = args.dataset_name
    if not source_root.is_dir():
        parser.error(f"SurgRIPE root does not exist: {source_root}")
    if not dataset_name or Path(dataset_name).name != dataset_name:
        parser.error("--dataset-name must be a single folder name")
    if args.n_surface_samples <= 0:
        parser.error("--n-surface-samples must be positive")

    # Discover present splits and source meshes before writing anything.
    available = []
    for spec in SPLITS:
        top, inner, split, scene_id, obj_id, instrument = spec
        source = source_for(source_root, top, inner)
        if source is not None:
            validate_split(source)
            available.append((spec, source))
    if not any(spec[2] == "train" for spec, _ in available):
        parser.error("No SurgRIPE training split found (expected LND_TRAIN/TRAIN and/or MFB_TRAIN/TRAIN)")

    output_root = data_root / "bop" / dataset_name
    det_dir = data_root / "detection_results" / dataset_name
    sample_dir = data_root / "surface_samples" / dataset_name
    normal_dir = data_root / "surface_samples_normals" / dataset_name
    if output_root.exists() and (not output_root.is_dir() or any(output_root.iterdir())):
        parser.error(f"Output already exists and is non-empty: {output_root}; choose another --dataset-name or move it")
    protected = []
    if not args.no_test_detections:
        protected.append(det_dir)
    if not args.no_surface_samples:
        protected.extend((sample_dir, normal_dir))
    collisions = [p for p in protected if p.exists() and (not p.is_dir() or any(p.iterdir()))]
    if collisions:
        parser.error("Refusing to overwrite existing generated files: " + ", ".join(map(str, collisions)))

    meshes: Dict[int, trimesh.Trimesh] = {}
    for obj_id, instrument in ((1, "LND"), (2, "MFB")):
        candidates = [source for spec, source in available if spec[4] == obj_id]
        if candidates:
            meshes[obj_id] = load_mesh(candidates[0])

    output_root.mkdir(parents=True, exist_ok=True)
    models_dir = output_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    info = {}
    for obj_id, mesh in meshes.items():
        mesh.export(str(models_dir / f"obj_{obj_id:06d}.ply"), file_type="ply")
        info[str(obj_id)] = model_info(mesh)
    (models_dir / "models_info.json").write_text(json.dumps(info, indent=2) + "\n")
    (output_root / "dataset_info.md").write_text(
        "# SurgRIPE converted to BOP\n\n"
        "Object IDs: 1 = LND; 2 = MFB. Scene IDs: train/000001 = LND, "
        "train/000002 = MFB, test/000001 = LND, test/000002 = LND occluded, "
        "test/000003 = MFB, test/000004 = MFB occluded.\n\n"
        "The converter preserves source mesh and pose units. Verify they use the "
        "same units and coordinate frame; SurfSurg6D/BOP pose evaluation expects "
        "millimeters.\n"
    )

    detections: List[Tuple[int, int, int, List[float]]] = []
    frame_count = 0
    for spec, source in available:
        top, inner, split, scene_id, obj_id, instrument = spec
        _, _, _, K = validate_split(source)
        frame_count += convert_split(source, output_root, split, scene_id, obj_id,
                                     instrument, K, meshes[obj_id], detections)

    if not args.no_test_detections and detections:
        det_dir = data_root / "detection_results" / dataset_name
        det_dir.mkdir(parents=True, exist_ok=True)
        np.save(det_dir / "scene_ids.npy", np.asarray([d[0] for d in detections], dtype=np.int32))
        np.save(det_dir / "view_ids.npy", np.asarray([d[1] for d in detections], dtype=np.int32))
        np.save(det_dir / "obj_ids.npy", np.asarray([d[2] for d in detections], dtype=np.int32))
        np.save(det_dir / "bboxes.npy", np.asarray([d[3] for d in detections], dtype=np.float32))
        print(f"Wrote {len(detections)} GT-mask-derived test boxes to {det_dir}")

    if not args.no_surface_samples:
        sample_dir = data_root / "surface_samples" / dataset_name
        normal_dir = data_root / "surface_samples_normals" / dataset_name
        sample_dir.mkdir(parents=True, exist_ok=True)
        normal_dir.mkdir(parents=True, exist_ok=True)
        for obj_id, mesh in meshes.items():
            points, face_ids = trimesh.sample.sample_surface(mesh, args.n_surface_samples)
            normals = mesh.face_normals[face_ids]
            save_point_ply(sample_dir / f"obj_{obj_id:06d}.ply", points)
            save_point_ply(normal_dir / f"obj_{obj_id:06d}.ply", normals)
        print(f"Wrote surface samples and normals to {sample_dir} and {normal_dir}")

    print(f"Converted {frame_count} frames for {len(meshes)} object(s) into {output_root}")
    print("Note: generated test boxes come from ground-truth masks; use them for pose evaluation with oracle boxes.")


if __name__ == "__main__":
    main()
