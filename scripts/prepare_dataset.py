"""构建地铁隧道混凝土裂缝 + 管片拼装缝（环缝/纵缝）抗干扰 YOLO-seg 数据集。

数据构成：
1. 真实隧道衬砌裂缝数据：Complex Tunnel Crack Dataset (CTCD) 250 train + 42 val
2. 真实裂缝 + 管片拼装缝（环缝/纵缝/T形接缝）共存困难正样本：仅标注真实裂缝，接缝作为背景
3. 真实隧道混凝土背景 + 纯管片拼装缝困难负样本（空标签）：直接抑制模型将接缝误检为裂缝
4. 2×2 拼装多管片视场合成样本（512×512）：模拟盾构隧道大幅面巡检画面与接缝边界
5. 预留 --extra-dir 接口，支持后续一键合并 Tunnel200 等第三方图像+掩膜数据
"""

import argparse
import os
import random
import shutil
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)


def mask_to_yolo_polygons(
    mask_gray: np.ndarray,
    class_id: int = 0,
    min_area_px: float = 12.0,
) -> List[str]:
    """将二值裂缝掩膜转换为 YOLO-seg 归一化多边形标注行。"""
    h, w = mask_gray.shape[:2]
    binary = ((mask_gray > 127).astype(np.uint8)) * 255
    if np.count_nonzero(binary) == 0:
        return []

    # 极细裂缝（1px）做一次微小闭运算确保轮廓封闭、不被多边形化退化丢弃
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    refined = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(refined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines: List[str] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area_px:
            continue
        # 温和简化多边形点数，保留裂缝弯折细节
        peri = cv2.arcLength(cnt, True)
        eps = max(0.8, 0.0025 * peri)
        approx = cv2.approxPolyDP(cnt, eps, True)
        if len(approx) < 3:
            approx = cnt
        if len(approx) < 3:
            continue

        pts = approx.reshape(-1, 2)
        coords: List[str] = []
        for x, y in pts:
            nx = float(np.clip(x / float(w), 0.0, 1.0))
            ny = float(np.clip(y / float(h), 0.0, 1.0))
            coords.append(f"{nx:.6f} {ny:.6f}")
        lines.append(f"{class_id} " + " ".join(coords))
    return lines


def draw_realistic_lining_seam(
    img_bgr: np.ndarray,
    orientation: str = "horizontal",
    pos_ratio: Optional[float] = None,
    width_px: Optional[int] = None,
    with_t_joint: bool = False,
) -> np.ndarray:
    """在真实隧道混凝土底图上渲染逼真的盾构管片拼装缝（环缝/纵缝/倒角阴影/螺栓孔）。"""
    out = img_bgr.astype(np.float32).copy()
    h, w = out.shape[:2]

    def _draw_single_groove(p1: Tuple[int, int], p2: Tuple[int, int], groove_w: int) -> None:
        # 1. 管片拼装缝倒角暗槽（主暗带）
        seam_layer = np.zeros((h, w), dtype=np.float32)
        cv2.line(seam_layer, p1, p2, 1.0, thickness=groove_w, lineType=cv2.LINE_AA)
        seam_soft = cv2.GaussianBlur(seam_layer, (3, 3), 0)

        # 2. 倒角一侧微亮反光边 + 另一侧渐变阴影（模拟隧道斜向照明下的管片倒角立体感）
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        norm = max(np.hypot(dx, dy), 1.0)
        nx, ny = -dy / norm, dx / norm  # 单位法向
        shift = max(1, groove_w // 2 + 1)

        hi_p1 = (int(p1[0] + nx * shift), int(p1[1] + ny * shift))
        hi_p2 = (int(p2[0] + nx * shift), int(p2[1] + ny * shift))
        sh_p1 = (int(p1[0] - nx * shift), int(p1[1] - ny * shift))
        sh_p2 = (int(p2[0] - nx * shift), int(p2[1] - ny * shift))

        hi_layer = np.zeros((h, w), dtype=np.float32)
        sh_layer = np.zeros((h, w), dtype=np.float32)
        cv2.line(hi_layer, hi_p1, hi_p2, 1.0, thickness=max(1, groove_w // 2), lineType=cv2.LINE_AA)
        cv2.line(sh_layer, sh_p1, sh_p2, 1.0, thickness=max(2, groove_w), lineType=cv2.LINE_AA)
        hi_layer = cv2.GaussianBlur(hi_layer, (5, 5), 0)
        sh_layer = cv2.GaussianBlur(sh_layer, (7, 7), 0)

        # 3. 暗槽内部加入轻微混凝土颗粒纹理，避免看起来像“人工纯黑直线”
        noise = np.random.normal(0.0, 6.0, size=(h, w, 1)).astype(np.float32)
        dark_strength = random.uniform(0.42, 0.72)
        shadow_strength = random.uniform(0.12, 0.28)
        highlight_strength = random.uniform(8.0, 22.0)

        out[:] = (
            out * (1.0 - seam_soft[..., None] * dark_strength)
            - sh_layer[..., None] * (out * shadow_strength)
            + hi_layer[..., None] * highlight_strength
            + seam_soft[..., None] * noise
        )

    groove_w = width_px if width_px is not None else random.randint(2, 6)
    jitter = int(min(h, w) * random.uniform(-0.025, 0.025))

    if orientation == "horizontal":
        y0 = int(h * (pos_ratio if pos_ratio is not None else random.uniform(0.18, 0.82)))
        p1 = (0, np.clip(y0 - jitter, 2, h - 3))
        p2 = (w - 1, np.clip(y0 + jitter, 2, h - 3))
        _draw_single_groove(p1, p2, groove_w)
        if with_t_joint:
            x_t = int(w * random.uniform(0.22, 0.78))
            if random.random() < 0.5:
                _draw_single_groove((x_t, 0), (x_t + jitter // 2, y0), max(2, groove_w - 1))
            else:
                _draw_single_groove((x_t, y0), (x_t + jitter // 2, h - 1), max(2, groove_w - 1))
    else:
        x0 = int(w * (pos_ratio if pos_ratio is not None else random.uniform(0.18, 0.82)))
        p1 = (np.clip(x0 - jitter, 2, w - 3), 0)
        p2 = (np.clip(x0 + jitter, 2, w - 3), h - 1)
        _draw_single_groove(p1, p2, groove_w)
        if with_t_joint:
            y_t = int(h * random.uniform(0.22, 0.78))
            if random.random() < 0.5:
                _draw_single_groove((0, y_t), (x0, y_t + jitter // 2), max(2, groove_w - 1))
            else:
                _draw_single_groove((x0, y_t), (w - 1, y_t + jitter // 2), max(2, groove_w - 1))

    # 偶发添加管片螺栓手孔/注浆孔暗影（真实盾构隧道干扰项）
    if random.random() < 0.35:
        cx = random.randint(int(w * 0.15), int(w * 0.85))
        cy = random.randint(int(h * 0.15), int(h * 0.85))
        rx = random.randint(5, 11)
        ry = random.randint(4, 9)
        hole_mask = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(hole_mask, (cx, cy), (rx, ry), 0, 0, 360, 1.0, -1, lineType=cv2.LINE_AA)
        hole_mask = cv2.GaussianBlur(hole_mask, (5, 5), 0)
        out[:] = out * (1.0 - hole_mask[..., None] * random.uniform(0.35, 0.58))

    return np.clip(out, 0, 255).astype(np.uint8)


def remove_crack_for_clean_concrete(img_bgr: np.ndarray, mask_gray: np.ndarray) -> np.ndarray:
    """利用图像修复从真实隧道图中擦除裂缝，得到保留真实混凝土纹理与暗角的纯背景底图。"""
    dilated = cv2.dilate(((mask_gray > 127).astype(np.uint8)) * 255, np.ones((7, 7), np.uint8))
    return cv2.inpaint(img_bgr, dilated, inpaintRadius=5, flags=cv2.INPAINT_TELEA)


def save_sample(
    img_bgr: np.ndarray,
    mask_gray: Optional[np.ndarray],
    img_out_dir: Path,
    lbl_out_dir: Path,
    stem: str,
) -> bool:
    """保存图像与对应的 YOLO-seg 标签文件。"""
    img_path = img_out_dir / f"{stem}.jpg"
    lbl_path = lbl_out_dir / f"{stem}.txt"
    cv2.imwrite(str(img_path), img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    if mask_gray is None:
        lbl_path.write_text("", encoding="utf-8")
        return True

    lines = mask_to_yolo_polygons(mask_gray, class_id=0)
    lbl_path.write_text("\n".join(lines), encoding="utf-8")
    return len(lines) > 0


def build_split(
    pairs: List[Tuple[Path, Path]],
    split_name: str,
    out_root: Path,
    seam_pos_ratio: float,
    seam_neg_count: int,
    mosaic_count: int,
) -> dict:
    """构建单个数据划分（train 或 val），包含真实裂缝、接缝共存样本、纯接缝负样本和拼接管片图。"""
    img_dir = out_root / "images" / split_name
    lbl_dir = out_root / "labels" / split_name
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    stats = {
        "real_crack": 0,
        "crack_with_seam": 0,
        "pure_seam_negative": 0,
        "stitched_panel_512": 0,
    }

    loaded_cache: List[Tuple[str, np.ndarray, np.ndarray]] = []
    for img_p, msk_p in pairs:
        img = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        msk = cv2.imread(str(msk_p), cv2.IMREAD_GRAYSCALE)
        if img is None or msk is None:
            continue
        stem = img_p.stem
        loaded_cache.append((stem, img, msk))
        # Part A: 原始真实隧道裂缝样本
        save_sample(img, msk, img_dir, lbl_dir, f"ctcd_{stem}")
        stats["real_crack"] += 1

    # Part B: 真实裂缝 + 管片拼装缝（环缝/纵缝/T形缝）共存困难正样本
    n_seam_pos = int(len(loaded_cache) * seam_pos_ratio)
    chosen_pos = random.sample(loaded_cache, k=min(n_seam_pos, len(loaded_cache)))
    for idx, (stem, img, msk) in enumerate(chosen_pos):
        orient = "horizontal" if idx % 2 == 0 else "vertical"
        with_t = (idx % 3 == 0)
        aug_img = draw_realistic_lining_seam(img, orientation=orient, with_t_joint=with_t)
        # 仅保留真实裂缝标注，不标注接缝！
        save_sample(aug_img, msk, img_dir, lbl_dir, f"seam_pos_{stem}_{idx:03d}")
        stats["crack_with_seam"] += 1

    # Part C: 真实隧道混凝土底图 + 纯管片拼装缝困难负样本（空标签）
    chosen_neg = random.choices(loaded_cache, k=seam_neg_count)
    for idx, (stem, img, msk) in enumerate(chosen_neg):
        clean_bg = remove_crack_for_clean_concrete(img, msk)
        orient = "horizontal" if idx % 2 == 0 else "vertical"
        with_t = (idx % 2 == 0)
        seam_only = draw_realistic_lining_seam(clean_bg, orientation=orient, with_t_joint=with_t)
        # 偶尔再叠加一条平行/垂直接缝增强多样性
        if idx % 4 == 0:
            other = "vertical" if orient == "horizontal" else "horizontal"
            seam_only = draw_realistic_lining_seam(seam_only, orientation=other, with_t_joint=False)
        save_sample(seam_only, None, img_dir, lbl_dir, f"seam_neg_{idx:03d}")
        stats["pure_seam_negative"] += 1

    # Part D: 2×2 拼装多管片 512×512 宽视场样本（边界带真实管片环缝+纵缝）
    for idx in range(mosaic_count):
        quads = random.sample(loaded_cache, k=min(4, len(loaded_cache)))
        if len(quads) < 4:
            quads = random.choices(loaded_cache, k=4)

        tiles_img = []
        tiles_msk = []
        for q_idx, (_, q_img, q_msk) in enumerate(quads):
            # 让部分象限保持为无裂缝混凝土管片，贴近真实巡检画面（并非整屏全是裂缝）
            if q_idx in (1, 2) and random.random() < 0.45:
                q_img = remove_crack_for_clean_concrete(q_img, q_msk)
                q_msk = np.zeros_like(q_msk)
            tiles_img.append(cv2.resize(q_img, (256, 256)))
            tiles_msk.append(cv2.resize(q_msk, (256, 256), interpolation=cv2.INTER_NEAREST))

        top_img = np.hstack([tiles_img[0], tiles_img[1]])
        bot_img = np.hstack([tiles_img[2], tiles_img[3]])
        big_img = np.vstack([top_img, bot_img])

        top_msk = np.hstack([tiles_msk[0], tiles_msk[1]])
        bot_msk = np.hstack([tiles_msk[2], tiles_msk[3]])
        big_msk = np.vstack([top_msk, bot_msk])

        # 在 2×2 管片拼接中线处渲染真实环缝与纵缝（仅标注裂缝，不标注接缝）
        big_img = draw_realistic_lining_seam(big_img, orientation="horizontal", pos_ratio=0.5, width_px=random.randint(3, 6))
        big_img = draw_realistic_lining_seam(big_img, orientation="vertical", pos_ratio=0.5, width_px=random.randint(3, 6))

        save_sample(big_img, big_msk, img_dir, lbl_dir, f"panel512_{idx:03d}")
        stats["stitched_panel_512"] += 1

    return stats


def collect_image_mask_pairs(img_dir: Path, msk_dir: Path) -> List[Tuple[Path, Path]]:
    exts = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    msk_map = {p.stem: p for p in msk_dir.iterdir() if p.suffix.lower() in exts}
    pairs: List[Tuple[Path, Path]] = []
    for p in sorted(img_dir.iterdir()):
        if p.suffix.lower() in exts and p.stem in msk_map:
            pairs.append((p, msk_map[p.stem]))
    return pairs


def export_demo_samples(val_img_dir: Path, demo_dir: Path) -> None:
    """从验证集中挑出典型样例（含纯裂缝、裂缝+接缝、512多管片、纯接缝对照图）存入 sample_images/。"""
    demo_dir.mkdir(parents=True, exist_ok=True)
    picks = [
        ("ctcd_", "01_tunnel_real_crack_A.jpg", 0),
        ("ctcd_", "02_tunnel_real_crack_B.jpg", 5),
        ("seam_pos_", "03_crack_with_ring_seam.jpg", 0),
        ("seam_pos_", "04_crack_with_longitudinal_seam.jpg", 1),
        ("panel512_", "05_multi_segment_512_cracks_and_seams.jpg", 0),
        ("seam_neg_", "06_pure_lining_seam_negative_control.jpg", 0),
    ]
    all_files = sorted(val_img_dir.glob("*.jpg"))
    for prefix, target_name, offset in picks:
        matches = [p for p in all_files if p.name.startswith(prefix)]
        if matches:
            src = matches[min(offset, len(matches) - 1)]
            shutil.copy2(src, demo_dir / target_name)


def main() -> None:
    parser = argparse.ArgumentParser(description="构建地铁隧道裂缝+管片拼装缝抗干扰 YOLO-seg 数据集")
    parser.add_argument("--ctcd-root", type=str, default="data/raw_ctcd/Complex Tunnel Crack Dataset (CTCD)")
    parser.add_argument("--extra-dir", type=str, default="", help="可选：外部数据目录（需含 images/ 与 masks/，如 Tunnel200）")
    parser.add_argument("--out-dir", type=str, default="data/yolo_tunnel_seg")
    parser.add_argument("--demo-dir", type=str, default="sample_images")
    args = parser.parse_args()

    seed_everything(42)
    ctcd_root = Path(args.ctcd_root)
    out_root = Path(args.out_dir)
    if out_root.exists():
        shutil.rmtree(out_root)

    train_pairs = collect_image_mask_pairs(ctcd_root / "train", ctcd_root / "trainannot")
    val_pairs = collect_image_mask_pairs(ctcd_root / "val", ctcd_root / "valannot")

    if args.extra_dir:
        extra = Path(args.extra_dir)
        extra_pairs = collect_image_mask_pairs(extra / "images", extra / "masks")
        random.shuffle(extra_pairs)
        split_idx = int(len(extra_pairs) * 0.85)
        train_pairs.extend(extra_pairs[:split_idx])
        val_pairs.extend(extra_pairs[split_idx:])
        print(f"已合并外部数据集 {len(extra_pairs)} 对（train +{split_idx}, val +{len(extra_pairs) - split_idx}）")

    print(f"原始真实隧道样本：train={len(train_pairs)}, val={len(val_pairs)}")

    train_stats = build_split(
        pairs=train_pairs,
        split_name="train",
        out_root=out_root,
        seam_pos_ratio=0.60,
        seam_neg_count=80,
        mosaic_count=60,
    )
    val_stats = build_split(
        pairs=val_pairs,
        split_name="val",
        out_root=out_root,
        seam_pos_ratio=0.50,
        seam_neg_count=16,
        mosaic_count=12,
    )

    yaml_content = (
        f"path: {out_root.resolve().as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        f"  0: crack\n"
    )
    (out_root / "dataset.yaml").write_text(yaml_content, encoding="utf-8")

    export_demo_samples(out_root / "images" / "val", Path(args.demo_dir))

    print("Train split stats:", train_stats, "Total:", sum(train_stats.values()))
    print("Val split stats:", val_stats, "Total:", sum(val_stats.values()))
    print("Dataset YAML written to:", out_root / "dataset.yaml")


if __name__ == "__main__":
    main()
