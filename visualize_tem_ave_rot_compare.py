import os
import re
import glob
import numpy as np
import matplotlib.pyplot as plt

ROOT = "/data02/WRF_0507"

TEM_DIR = os.path.join(ROOT, "cfd_tem_rot")
AVE_DIR = os.path.join(ROOT, "cfd_timeave_rot")
OUT_DIR = os.path.join(ROOT, "visual_tem_ave_rot_initial")

TARGET_V = ["v1"]

# 你的裁剪后数据应该是 [C, 431, 431, Z]
Z_LAYERS = [0, 1, 2, 3, 4, 5]

VMIN = 0
VMAX = 1

SHOW_MASK = True

os.makedirs(OUT_DIR, exist_ok=True)


def get_speed(arr, z):
    u = arr[0, :, :, z]
    v = arr[1, :, :, z]
    w = arr[2, :, :, z]
    return np.sqrt(u**2 + v**2 + w**2)


def get_mask(arr, z):
    if arr.shape[0] < 4:
        return None

    mask = arr[3, :, :, z]

    if mask.max() <= 0:
        return None

    return mask


def add_mask(ax, mask):
    if mask is None:
        return

    overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
    overlay[mask > 0.5] = [1, 1, 1, 0.85]
    ax.imshow(overlay, origin="lower")
    ax.contour(mask > 0.5, colors="black", linewidths=0.4, origin="lower")


def find_ave_file(v_name, angle):
    candidates = [
        os.path.join(AVE_DIR, f"{v_name}_LG_{angle}_ave.npy"),
        os.path.join(AVE_DIR, f"{v_name}_LG_{angle}_timeave.npy"),
        os.path.join(AVE_DIR, f"{v_name}_LG_{angle}_tem.npy"),
    ]

    for p in candidates:
        if os.path.exists(p):
            return p

    return None


def visualize_pair(tem_path, ave_path):
    tem_name = os.path.basename(tem_path)

    match = re.match(r"(v\d+)_LG_(\d+angle)_tem\.npy", tem_name)
    if not match:
        print(f"[skip] 文件名不匹配: {tem_name}")
        return

    v_name = match.group(1)
    angle = match.group(2)

    tem = np.load(tem_path)
    ave = np.load(ave_path)

    print(f"\n处理: {v_name}, {angle}")
    print("  tem:", tem.shape, tem.dtype, tem.min(), tem.max())
    print("  ave:", ave.shape, ave.dtype, ave.min(), ave.max())

    max_z = min(tem.shape[-1], ave.shape[-1])

    for z in Z_LAYERS:
        if z >= max_z:
            print(f"  [skip] z={z} 超出范围 max_z={max_z - 1}")
            continue

        tem_speed = get_speed(tem, z)
        ave_speed = get_speed(ave, z)

        mask = get_mask(tem, z) if SHOW_MASK else None

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        im0 = axes[0].imshow(
            tem_speed,
            cmap="jet",
            vmin=VMIN,
            vmax=VMAX,
            origin="lower",
        )
        axes[0].set_title(f"TEM rot | {v_name} {angle} | z={z}")
        add_mask(axes[0], mask)

        im1 = axes[1].imshow(
            ave_speed,
            cmap="jet",
            vmin=VMIN,
            vmax=VMAX,
            origin="lower",
        )
        axes[1].set_title(f"AVE rot | {v_name} {angle} | z={z}")
        add_mask(axes[1], mask)

        plt.colorbar(im1, ax=axes, fraction=0.035, pad=0.04)
        plt.tight_layout()

        out_name = f"{v_name}_{angle}_z{z:02d}_tem_ave_rot.png"
        out_path = os.path.join(OUT_DIR, out_name)
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        print(f"  saved: {out_path}")
        print(
            f"  z={z} | "
            f"TEM mean/std={tem_speed.mean():.3f}/{tem_speed.std():.3f} | "
            f"AVE mean/std={ave_speed.mean():.3f}/{ave_speed.std():.3f} | "
            f"|TEM-AVE| mean={np.abs(tem_speed - ave_speed).mean():.3f}"
        )


def main():
    tem_files = []
    for v in TARGET_V:
        tem_files.extend(glob.glob(os.path.join(TEM_DIR, f"{v}_LG_*angle_tem.npy")))

    tem_files = sorted(tem_files)

    if not tem_files:
        print(f"[error] 没找到 tem 文件: {TEM_DIR}")
        return

    print(f"找到 TEM 文件数量: {len(tem_files)}")

    for tem_path in tem_files:
        tem_name = os.path.basename(tem_path)

        match = re.match(r"(v\d+)_LG_(\d+angle)_tem\.npy", tem_name)
        if not match:
            continue

        v_name = match.group(1)
        angle = match.group(2)

        ave_path = find_ave_file(v_name, angle)
        if ave_path is None:
            print(f"[skip] 找不到对应 ave 文件: {v_name}, {angle}")
            continue

        visualize_pair(tem_path, ave_path)

    print(f"\n完成，图片保存在: {OUT_DIR}")


if __name__ == "__main__":
    main()