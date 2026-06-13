# visualize_txt_bboxes_open3d.py
import argparse
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

def load_lidar_bin(path):
    pts = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
    return pts[:, :3]

def read_calib(calib_path):
    data = {}
    with open(calib_path, "r") as f:
        for line in f:
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            try:
                nums = np.array([float(x) for x in value.strip().split()], dtype=np.float32)
            except ValueError:
                continue
            data[key] = nums

    P2 = data["P2"].reshape(3, 4)

    R0 = np.eye(4, dtype=np.float32)
    R0[:3, :3] = data["R0_rect"].reshape(3, 3)

    Tr = np.eye(4, dtype=np.float32)
    Tr[:3, :4] = data["Tr_velo_to_cam"].reshape(3, 4)

    return P2, R0, Tr


def color_points_from_image(points_xyz, image_path, calib_path, default_color=(0.65, 0.65, 0.65)):
    try:
        img = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32) / 255.0
    except Exception as e:
        print(f"WARNING: could not load image colors from {image_path}: {e}")
        colors = np.tile(np.asarray(default_color, dtype=np.float32), (len(points_xyz), 1))
        visible = np.zeros((len(points_xyz),), dtype=bool)
        return colors, visible

    H, W = img.shape[:2]

    P2, R0, Tr = read_calib(calib_path)

    pts = np.asarray(points_xyz, dtype=np.float32)
    pts_h = np.concatenate([pts[:, :3], np.ones((len(pts), 1), dtype=np.float32)], axis=1)

    pts_rect = (R0 @ Tr @ pts_h.T).T
    depth = pts_rect[:, 2]

    img_h = (P2 @ pts_rect.T).T
    u = img_h[:, 0] / np.maximum(img_h[:, 2], 1e-6)
    v = img_h[:, 1] / np.maximum(img_h[:, 2], 1e-6)

    ui = np.round(u).astype(np.int32)
    vi = np.round(v).astype(np.int32)

    colors = np.tile(np.asarray(default_color, dtype=np.float32), (len(pts), 1))

    mask = (
        (depth > 0) &
        (ui >= 0) & (ui < W) &
        (vi >= 0) & (vi < H)
    )

    colors[mask] = img[vi[mask], ui[mask]]
    return colors, mask


def load_pred_txt(path, score_thresh=0.0):
    boxes, scores, labels = [], [], []

    if not path.exists():
        raise FileNotFoundError(path)

    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            vals = line.split()
            vals = [float(x) for x in vals]

            if len(vals) < 7:
                continue

            box = vals[:7]
            score = vals[7] if len(vals) >= 8 else 1.0
            label = int(vals[8]) if len(vals) >= 9 else 1

            if score >= score_thresh:
                boxes.append(box)
                scores.append(score)
                labels.append(label)

    return np.asarray(boxes, dtype=np.float32), np.asarray(scores), np.asarray(labels)


def make_pointcloud(points, colors=None, fallback_color=(0.65, 0.65, 0.65)):
    points = np.asarray(points)[:, :3]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    if colors is None:
        colors = np.tile(np.asarray(fallback_color, dtype=float), (len(points), 1))
    else:
        colors = np.asarray(colors, dtype=float)
        colors = np.clip(colors, 0.0, 1.0)

    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd

def load_velodyne_depth(path):
    arr = np.load(path)
    arr = np.asarray(arr)

    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError(f"Unexpected velodyne_depth shape: {arr.shape}")

    return arr[:, :3]


def make_box(box, color=(0.0, 1.0, 0.0)):
    # box = [x, y, z, dx, dy, dz, yaw]
    x, y, z, dx, dy, dz, yaw = box[:7]

    center = np.array([x, y, z], dtype=float)
    extent = np.array([dx, dy, dz], dtype=float)

    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([
        [c, -s, 0],
        [s,  c, 0],
        [0,  0, 1],
    ], dtype=float)

    obb = o3d.geometry.OrientedBoundingBox(center, R, extent)
    ls = o3d.geometry.LineSet.create_from_oriented_bounding_box(obb)
    ls.paint_uniform_color(color)
    return ls


def find_bbox_file(dump_dir, frame):
    candidates = [
        dump_dir / f"{frame}_pred_boxes.txt",
        dump_dir / f"{frame}.txt",
    ]

    for p in candidates:
        if p.exists():
            return p

    raise FileNotFoundError(
        "Could not find bbox txt. Tried:\n" + "\n".join(str(p) for p in candidates)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kitti_root", required=True)
    parser.add_argument("--dump_dir", required=True)
    parser.add_argument("--frame", required=True, help="e.g. 000015")
    parser.add_argument("--split", default="training")
    parser.add_argument("--score_thresh", type=float, default=0.0)
    parser.add_argument("--use_velodyne_depth", action="store_true")
    args = parser.parse_args()

    kitti_root = Path(args.kitti_root)
    dump_dir = Path(args.dump_dir)

    lidar_path = kitti_root / args.split / "velodyne" / f"{args.frame}.bin"

    velodyne_depth_path = kitti_root / args.split / "velodyne_depth" / f"{args.frame}.npy"

    bbox_path = find_bbox_file(dump_dir, args.frame)

    image_path = kitti_root / args.split / "image_2" / f"{args.frame}.png"
    calib_path = kitti_root / args.split / "calib" / f"{args.frame}.txt"

    if args.use_velodyne_depth:
        points = load_velodyne_depth(velodyne_depth_path)
        print("Using velodyne_depth:", velodyne_depth_path)
    else:
        points = load_lidar_bin(lidar_path)
        print("Using raw velodyne:", lidar_path)
    
    boxes, scores, labels = load_pred_txt(bbox_path, args.score_thresh)

    raw_colors, raw_visible = color_points_from_image(points, image_path, calib_path)

    print("LiDAR:", lidar_path)
    print("BBox :", bbox_path)
    print("points:", points.shape)
    print("boxes :", boxes.shape)

    for i, (box, score, label) in enumerate(zip(boxes, scores, labels)):
        print(f"{i}: score={score:.3f}, label={label}, box={np.round(box, 3)}")


    geoms = []
    geoms.append(make_pointcloud(points, colors=raw_colors))
    print(f"Raw points colorized from image: {raw_visible.sum()}/{len(raw_visible)}")

    for box in boxes:
        geoms.append(make_box(box, color=(0.0, 1.0, 0.0)))

    geoms.append(o3d.geometry.TriangleMesh.create_coordinate_frame(size=3.0))

    print()
    print("gray  = LiDAR points")
    print("green = predicted bboxes")
    print("Q / Esc to close")

    vis = o3d.visualization.Visualizer()
    vis.create_window(
        window_name=f"KITTI {args.frame}",
        width=1600,
        height=950,
    )

    for g in geoms:
        vis.add_geometry(g)

    opt = vis.get_render_option()
    opt.background_color = np.asarray([0.0, 0.0, 0.0])  # black
    opt.point_size = 2.0
    opt.line_width = 3.0

    vis.run()
    vis.destroy_window()


if __name__ == "__main__":
    main()