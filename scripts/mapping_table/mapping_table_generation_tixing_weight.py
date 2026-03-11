#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
按 tixingMatch 的拼接方法生成映射表，包含权重信息。
支持双相机加权融合。
"""

import os
import sys
import struct
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# 从 tixingMatch 引入拼接核心逻辑
_script_dir = os.path.dirname(os.path.abspath(__file__))
_h_matrix_dir = os.path.join(_script_dir, "..", "H_matrix")
if _h_matrix_dir not in sys.path:
    sys.path.insert(0, _h_matrix_dir)
from tixingMatch import (
    compute_homography,
    find_split_column,
    color_transfer,
)

# 引入保存格式与常量
from mapping_table_generation import (
    MAPPING_TABLE_VERSION,
    MAPPING_TABLE_RESERVED_BYTES,
    BYTES_PER_KB,
    FLOAT_PRECISION,
    determine_vertical_crop,
)

# ------------------------- 配置 ------------------------- #
IMG_FILES: Sequence[str] = [
    "/home/ling/stitch2/1.jpg",
    "/home/ling/stitch2/2.jpg",
    "/home/ling/stitch2/3.jpg",
    "/home/ling/stitch2/4.jpg",
    "/home/ling/stitch2/5.jpg",
    "/home/ling/stitch2/6.jpg",
    "/home/ling/stitch2/7.jpg",
    "/home/ling/stitch2/8.jpg"
]

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output_tixing_weight_mapping")
os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGET_CANVAS_HEIGHT: Optional[int] = 2160  # 若设置且画布更高则上下裁剪；None 表示不裁剪

INVALID_CAM = 65535  # 源图无效标记


# ------------------------- 带权重与源图追踪的拼接 ------------------------- #

def stitch_right_to_img2_with_weight_map(
    img1: np.ndarray,
    img2: np.ndarray,
    H: np.ndarray,
    split_col: int,
    img1_cam_id: int,
    prev_src_map: np.ndarray,
) -> Tuple[np.ndarray, Tuple[int, int], Tuple[int, int], int, np.ndarray]:
    """
    维护双相机源图映射及权重。
    prev_src_map: (h2, w2, 8) float32，每像素 (cam1, x1, y1, w1, cam2, x2, y2, w2)
    """
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    right_part = img1[:, split_col:].copy()
    h_r, w_r = right_part.shape[:2]

    H_inv = np.linalg.inv(H)

    corners_r = np.array(
        [[0, 0], [w_r - 1, 0], [w_r - 1, h_r - 1], [0, h_r - 1]],
        dtype=np.float32,
    ).reshape(-1, 1, 2)
    corners_r_abs = corners_r.copy()
    corners_r_abs[:, 0, 0] += split_col
    corners_in_img2 = cv2.perspectiveTransform(corners_r_abs, H_inv).reshape(-1, 2)

    all_corners = np.vstack([
        np.array([[0, 0], [w2 - 1, 0], [w2 - 1, h2 - 1], [0, h2 - 1]], dtype=np.float32),
        corners_in_img2,
    ])
    min_x = int(np.floor(np.min(all_corners[:, 0])))
    max_x = int(np.ceil(np.max(all_corners[:, 0])))
    min_y = int(np.floor(np.min(all_corners[:, 1])))
    max_y = int(np.ceil(np.max(all_corners[:, 1])))

    canvas_width = max_x - min_x + 1
    canvas_height = max_y - min_y + 1

    translation = np.array(
        [[1, 0, -min_x], [0, 1, -min_y], [0, 0, 1]], dtype=np.float32
    )
    T_offset = np.array(
        [[1, 0, split_col], [0, 1, 0], [0, 0, 1]], dtype=np.float32
    )
    warp_matrix = translation @ H_inv @ T_offset

    warped_right = cv2.warpPerspective(
        right_part, warp_matrix, (canvas_width, canvas_height)
    )

    weight = np.linspace(1, 0, w_r, dtype=np.float32).reshape(1, w_r)
    weight = np.tile(weight, (h_r, 1))
    warped_weight = cv2.warpPerspective(
        weight,
        warp_matrix,
        (canvas_width, canvas_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    warped_weight = np.clip(warped_weight, 0, 1)
    w_flat = np.asarray(warped_weight).squeeze()

    canvas = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)
    x_offset = -min_x
    y_offset = -min_y
    canvas[y_offset : y_offset + h2, x_offset : x_offset + w2] = img2

    img2_mask = np.zeros((canvas_height, canvas_width), dtype=bool)
    img2_mask[y_offset : y_offset + h2, x_offset : x_offset + w2] = True

    # 新建 src_map, 8 个通道
    src_map = np.zeros((canvas_height, canvas_width, 8), dtype=np.float32)
    src_map[:, :, 0] = INVALID_CAM
    src_map[:, :, 4] = INVALID_CAM

    # 复制 img2 的原有映射
    src_map[y_offset : y_offset + h2, x_offset : x_offset + w2, :] = prev_src_map

    mask_right = np.sum(warped_right, axis=2) > 0
    only_right = mask_right & ~img2_mask
    overlap = mask_right & img2_mask

    H_fwd = H.astype(np.float64)
    cy_grid, cx_grid = np.mgrid[0:canvas_height, 0:canvas_width]
    pt_c = np.stack(
        [cx_grid.astype(np.float64) + min_x, cy_grid.astype(np.float64) + min_y],
        axis=-1,
    )
    pt_c_h = np.concatenate(
        [pt_c, np.ones((canvas_height, canvas_width, 1), dtype=np.float64)], axis=-1
    )
    pt_b = pt_c_h @ H_fwd.T
    pt_b = pt_b[:, :, :2] / pt_b[:, :, 2:3]
    x_b = np.round(pt_b[:, :, 0]).astype(np.float32)
    y_b = np.round(pt_b[:, :, 1]).astype(np.float32)

    valid_b = (
        (x_b >= 0) & (x_b < w1) & (y_b >= 0) & (y_b < h1) & (x_b >= split_col)
    )
    fill_right = only_right & valid_b
    src_map[fill_right, 0] = img1_cam_id
    src_map[fill_right, 1] = x_b[fill_right]
    src_map[fill_right, 2] = y_b[fill_right]
    src_map[fill_right, 3] = 1.0
    src_map[fill_right, 4] = INVALID_CAM

    valid_b_overlap = (x_b >= 0) & (x_b < w1) & (y_b >= 0) & (y_b < h1)
    overlap_valid = overlap & valid_b_overlap
    
    # 发生重叠时，保留右侧图像及原本在底图的第一层映射，做双向融合
    src_map[overlap_valid, 4:7] = src_map[overlap_valid, 0:3] # 原 cam1 转移到 cam2
    src_map[overlap_valid, 7] = 1.0 - w_flat[overlap_valid]   # 原 cam1 的权重变为 1 - w_flat
    
    src_map[overlap_valid, 0] = img1_cam_id
    src_map[overlap_valid, 1] = x_b[overlap_valid]
    src_map[overlap_valid, 2] = y_b[overlap_valid]
    src_map[overlap_valid, 3] = w_flat[overlap_valid]

    blended = canvas.copy()
    blended[only_right] = warped_right[only_right]
    if np.any(overlap):
        w = w_flat[overlap][:, np.newaxis]
        img2_vals = blended[overlap].astype(np.float32)
        right_vals = warped_right[overlap].astype(np.float32)
        fused = (w * right_vals + (1 - w) * img2_vals).astype(np.uint8)
        blended[overlap] = fused

    left_boundary_points = []
    for y in range(canvas_height):
        row = mask_right[y, :]
        if np.any(row):
            x_left = np.where(row)[0][0]
            left_boundary_points.append((x_left, y))
    if left_boundary_points:
        left_boundary_points.sort(key=lambda p: p[1])
        top_point = left_boundary_points[0]
        bottom_point = left_boundary_points[-1]
    else:
        top_point = (0, 0)
        bottom_point = (0, 0)

    return blended, top_point, bottom_point, y_offset, src_map


def stitch_left_part_with_weight_map(
    left_part: np.ndarray,
    right_canvas: np.ndarray,
    top_point: Tuple[int, int],
    bottom_point: Tuple[int, int],
    right_tr_y: int,
    img_b_cam_id: int,
    right_src_map: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    hL, wL = left_part.shape[:2]
    hR, wR = right_canvas.shape[:2]

    dst_center_x = (top_point[0] + bottom_point[0]) / 2.0
    dst_center_y = (top_point[1] + bottom_point[1]) / 2.0
    dst_tl_x = dst_center_x - (wL - 1)
    dst_tl_y = dst_center_y - hL / 2.0

    src_pts = np.float32(
        [[0, 0], [wL - 1, 0], [wL - 1, hL - 1], [0, hL - 1]]
    )
    dst_pts = np.float32([
        [dst_tl_x, right_tr_y],
        [top_point[0], top_point[1]],
        [bottom_point[0], bottom_point[1]],
        [dst_tl_x, hL],
    ])

    H_left = cv2.getPerspectiveTransform(src_pts, dst_pts)

    corners_left = src_pts.reshape(-1, 1, 2)
    corners_left_trans = cv2.perspectiveTransform(
        corners_left, H_left
    ).reshape(-1, 2)
    corners_right = np.float32(
        [[0, 0], [wR - 1, 0], [wR - 1, hR - 1], [0, hR - 1]]
    )
    all_corners = np.vstack([corners_left_trans, corners_right])
    min_x = int(np.floor(np.min(all_corners[:, 0])))
    max_x = int(np.ceil(np.max(all_corners[:, 0])))
    min_y = int(np.floor(np.min(all_corners[:, 1])))
    max_y = int(np.ceil(np.max(all_corners[:, 1])))

    final_width = max_x - min_x + 1
    final_height = max_y - min_y + 1

    final_canvas = np.zeros((final_height, final_width, 3), dtype=np.uint8)
    x_offset_right = -min_x
    y_offset_right = -min_y
    final_canvas[
        y_offset_right : y_offset_right + hR,
        x_offset_right : x_offset_right + wR,
    ] = right_canvas

    final_src_map = np.zeros((final_height, final_width, 8), dtype=np.float32)
    final_src_map[:, :, 0] = INVALID_CAM
    final_src_map[:, :, 4] = INVALID_CAM
    final_src_map[
        y_offset_right : y_offset_right + hR,
        x_offset_right : x_offset_right + wR,
    ] = right_src_map

    T = np.array(
        [[1, 0, -min_x], [0, 1, -min_y], [0, 0, 1]], dtype=np.float32
    )
    H_combined = T @ H_left
    H_combined_inv = np.linalg.inv(H_combined)

    warped_left = cv2.warpPerspective(
        left_part,
        H_combined,
        (final_width, final_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    mask_left = np.ones((hL, wL), dtype=np.uint8) * 255
    warped_mask = cv2.warpPerspective(
        mask_left,
        H_combined,
        (final_width, final_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    kernel = np.ones((3, 3), np.uint8)
    warped_mask = cv2.dilate(warped_mask, kernel, iterations=1)
    alpha = warped_mask.astype(np.float32) / 255.0
    alpha_flat = alpha
    alpha = alpha[:, :, np.newaxis]  # 扩展为3通道用于后续计算

    alpha_flat = alpha[:, :, 0]

    result_f = final_canvas.astype(np.float32)
    left_f = warped_left.astype(np.float32)
    blended = alpha * left_f + (1 - alpha) * result_f
    final_canvas = np.clip(blended, 0, 255).astype(np.uint8)

    mask_left_visible = warped_mask > 0
    fy_grid, fx_grid = np.mgrid[0:final_height, 0:final_width]
    pt_f = np.stack(
        [fx_grid.astype(np.float64), fy_grid.astype(np.float64)],
        axis=-1,
    )
    pt_f_h = np.concatenate(
        [pt_f, np.ones((final_height, final_width, 1), dtype=np.float64)], axis=-1
    )
    pt_l = pt_f_h @ H_combined_inv.T
    pt_l = pt_l[:, :, :2] / pt_l[:, :, 2:3]
    lx = np.round(pt_l[:, :, 0]).astype(np.float32)
    ly = np.round(pt_l[:, :, 1]).astype(np.float32)
    valid_l = (lx >= 0) & (lx < wL) & (ly >= 0) & (ly < hL)
    
    use_left = mask_left_visible & valid_l
    
    # 纯左侧部分（或非常高的权重处）作为主要映射
    only_left = use_left & (alpha_flat >= 0.99)
    overlap_left = use_left & (alpha_flat < 0.99) & (alpha_flat > 0.01)

    final_src_map[only_left, 0] = img_b_cam_id
    final_src_map[only_left, 1] = lx[only_left]
    final_src_map[only_left, 2] = ly[only_left]
    final_src_map[only_left, 3] = 1.0
    final_src_map[only_left, 4] = INVALID_CAM

    # 左右重叠部分：保留 bottom_canvas 作为 cam2
    final_src_map[overlap_left, 4:7] = final_src_map[overlap_left, 0:3]
    final_src_map[overlap_left, 7] = 1.0 - alpha_flat[overlap_left]
    
    final_src_map[overlap_left, 0] = img_b_cam_id
    final_src_map[overlap_left, 1] = lx[overlap_left]
    final_src_map[overlap_left, 2] = ly[overlap_left]
    final_src_map[overlap_left, 3] = alpha_flat[overlap_left]

    return final_canvas, final_src_map

# ------------------------- 保存格式 ------------------------- #

def save_column_major_map_with_weights(
    src_map: np.ndarray, crop_start: int, crop_end: int, output_path: str
):
    """
    保存为列主序 (column-major) 的二进制文件，格式：
    对于每个输出像素:
        uint16 cam1, uint16 x1, uint16 y1, float32 w1, uint16 cam2, uint16 x2, uint16 y2, float32 w2
    总字节数: W * H * 20 bytes
    """
    print(f"\n保存含权重的列扫描映射: {output_path}")
    h, w = src_map.shape[:2]
    out_h = crop_end - crop_start
    
    # 构建内存连续数组用于二进制导出
    # 格式: cam1, x1, y1, cam2, x2, y2 为 uint16, w1, w2 为 float32 (混合结构容易引发对齐问题，我们拆分写入或者组合为固定结构)
    # 简便起见，使用 struct 逐个像素打包，或者用更聪明的 numpy view。
    # 这里我们定义自定结构：
    dt = np.dtype([
        ('cam1', np.uint16),
        ('x1', np.uint16),
        ('y1', np.uint16),
        ('w1', np.float32),
        ('cam2', np.uint16),
        ('x2', np.uint16),
        ('y2', np.uint16),
        ('w2', np.float32),
    ])
    
    table = np.zeros((w, out_h), dtype=dt)
    
    cropped_map = src_map[crop_start:crop_end, :, :]
    
    table['cam1'] = np.clip(cropped_map[:, :, 0].T, 0, 65535).astype(np.uint16)
    table['x1'] = np.clip(cropped_map[:, :, 1].T, 0, 65535).astype(np.uint16)
    table['y1'] = np.clip(cropped_map[:, :, 2].T, 0, 65535).astype(np.uint16)
    table['w1'] = cropped_map[:, :, 3].T
    
    table['cam2'] = np.clip(cropped_map[:, :, 4].T, 0, 65535).astype(np.uint16)
    table['x2'] = np.clip(cropped_map[:, :, 5].T, 0, 65535).astype(np.uint16)
    table['y2'] = np.clip(cropped_map[:, :, 6].T, 0, 65535).astype(np.uint16)
    table['w2'] = cropped_map[:, :, 7].T

    table.tofile(output_path)
    size = os.path.getsize(output_path)
    print(f"✅ 含权重的映射完成，大小 {size} 字节")


def run_tixing_stitch_with_weight_map(
    imgs: List[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    n = len(imgs)
    if n == 0:
        raise ValueError("至少需要一张图像")
    if n == 1:
        h, w = imgs[0].shape[:2]
        src_map = np.zeros((h, w, 8), dtype=np.float32)
        src_map[:, :, 0] = 0
        src_map[:, :, 1] = np.arange(w, dtype=np.float32)[np.newaxis, :]
        src_map[:, :, 2] = np.arange(h, dtype=np.float32)[:, np.newaxis]
        src_map[:, :, 3] = 1.0
        src_map[:, :, 4] = INVALID_CAM
        return imgs[0].copy(), src_map, w, h

    img_tmp = imgs[n - 1].copy()
    h_tmp, w_tmp = img_tmp.shape[:2]
    src_map = np.zeros((h_tmp, w_tmp, 8), dtype=np.float32)
    src_map[:, :, 0] = n - 1
    xs = np.arange(w_tmp, dtype=np.float32)
    ys = np.arange(h_tmp, dtype=np.float32)
    src_map[:, :, 1] = xs[np.newaxis, :]
    src_map[:, :, 2] = ys[:, np.newaxis]
    src_map[:, :, 3] = 1.0
    src_map[:, :, 4] = INVALID_CAM

    for i in range(n - 1, 0, -1):
        img_a = imgs[i]
        img_b = imgs[i - 1]
        cam_b = i - 1
        print(f"拼接: 图像 {cam_b} -> 当前画布 (从右往左)...")
        
        img_b = color_transfer(img_b, img_tmp)
        
        H = compute_homography(img_b, img_tmp)
        split_col = find_split_column(img_b, img_tmp, H)
        right_canvas, top_pt, bottom_pt, right_tr_y, src_map = (
            stitch_right_to_img2_with_weight_map(
                img_b,
                img_tmp,
                H,
                split_col,
                img1_cam_id=cam_b,
                prev_src_map=src_map,
            )
        )
        left_part = img_b[:, :split_col]
        img_tmp, src_map = stitch_left_part_with_weight_map(
            left_part,
            right_canvas,
            top_pt,
            bottom_pt,
            right_tr_y,
            img_b_cam_id=cam_b,
            right_src_map=src_map,
        )

    canvas_h, canvas_w = img_tmp.shape[:2]
    return img_tmp, src_map, canvas_w, canvas_h


def main():
    if not IMG_FILES:
        raise ValueError("请填写待拼接图像路径 IMG_FILES")

    raw_images: List[np.ndarray] = []
    for path in IMG_FILES:
        if not os.path.exists(path):
            raise FileNotFoundError(f"找不到图像: {path}")
        img = cv2.imread(path)
        if img is None:
            raise ValueError(f"无法读取图像: {path}")
        raw_images.append(img)

    raw_h, raw_w = raw_images[0].shape[:2]
    print(f"图像尺寸: {raw_w}x{raw_h}, 共 {len(raw_images)} 张")

    final_canvas, final_src_map, canvas_w, canvas_h = run_tixing_stitch_with_weight_map(
        raw_images
    )

    cv2.imwrite(os.path.join(OUTPUT_DIR, "panorama_tixing_weight.jpg"), final_canvas)
    print(f"画布尺寸: {canvas_w}x{canvas_h}")

    crop_start, crop_end = determine_vertical_crop(
        canvas_h, TARGET_CANVAS_HEIGHT or 0
    )
    if crop_start > 0 or crop_end < canvas_h:
        print(f"垂直裁剪: 行 {crop_start}..{crop_end} (目标高度 {crop_end - crop_start})")

    col_path = os.path.join(OUTPUT_DIR, "hk_tixing_weight.bin")
    save_column_major_map_with_weights(
        final_src_map, crop_start, crop_end, col_path
    )

    print("\n按 tixingMatch 拼接的带权重映射表生成完成。")


if __name__ == "__main__":
    main()
