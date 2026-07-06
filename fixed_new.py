import os
import glob
import re
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import rotate

# ================= 配置区域 =================
folder_path = r"/data02/WRF_0507/Norm_tem_rot"
save_dir = r"/data02/Unet/dataset/cfddata_new"

TARGET_HW = 201
TARGET_Z = 30

height_layer = 0

rotation_map = {
    '180': 0,
    '135': 45,
    '90': 90,
    '45': 135,
    '225': -45,
    '270': -90,
    '315': -135,
    '0': 180,
}
# ============================================


def center_crop(data, target_hw=201, target_z=30):
    """
    data:
      4D: [C, H, W, Z]
      3D: [H, W, Z]

    return:
      4D: [3, target_hw, target_hw, target_z]
      3D: [target_hw, target_hw, target_z]
    """
    if data.ndim == 4:
        _, H, W, Z = data.shape

        y0 = (H - target_hw) // 2
        x0 = (W - target_hw) // 2

        if y0 < 0 or x0 < 0:
            raise ValueError(f"源数据尺寸太小，不能裁成 {target_hw}x{target_hw}: {data.shape}")

        z_end = min(target_z, Z)
        cropped = data[:3, y0:y0 + target_hw, x0:x0 + target_hw, :z_end]

    elif data.ndim == 3:
        H, W, Z = data.shape

        y0 = (H - target_hw) // 2
        x0 = (W - target_hw) // 2

        if y0 < 0 or x0 < 0:
            raise ValueError(f"源数据尺寸太小，不能裁成 {target_hw}x{target_hw}: {data.shape}")

        z_end = min(target_z, Z)
        cropped = data[y0:y0 + target_hw, x0:x0 + target_hw, :z_end]

    else:
        raise ValueError(f"不支持的数据维度: {data.ndim}, shape={data.shape}")

    return cropped.astype(np.float32)


def process_and_visualize_cfd():
    os.makedirs(save_dir, exist_ok=True)

    search_pattern = os.path.join(folder_path, "v*_LG_*angle_tem.npy")
    npy_files = sorted(glob.glob(search_pattern))

    if not npy_files:
        print(f"未找到匹配的 .npy 文件，请检查路径: {search_pattern}")
        return

    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False

    for filepath in npy_files:
        filename = os.path.basename(filepath)

        match = re.search(r'_(\d+)angle_', filename)
        if not match:
            print(f"跳过无法识别角度的文件: {filename}")
            continue

        angle_str = match.group(1)
        if angle_str not in rotation_map:
            print(f"跳过未知角度文件: {filename}")
            continue

        rot_angle = rotation_map[angle_str]

        read = np.load(filepath)
        print(f"\n处理文件: {filename}")
        print(f"  原始形状: {read.shape}")
        print(f"  旋转角度: {rot_angle}°")

        if read.ndim == 4:
            axes_to_rotate = (1, 2)
        elif read.ndim == 3:
            axes_to_rotate = (0, 1)
        else:
            print(f"  不支持的数据维度 {read.ndim}，跳过。")
            continue

        if rot_angle != 0:
            rotated_data = rotate(
                read,
                rot_angle,
                axes=axes_to_rotate,
                reshape=False,
                order=1,
                mode="constant",
                cval=0.0,
            )
        else:
            rotated_data = read.copy()

        cropped_data = center_crop(
            rotated_data,
            target_hw=TARGET_HW,
            target_z=TARGET_Z,
        )

        save_filename = filename.replace("_ave.npy", "_tem.npy")
        save_path = os.path.join(save_dir, save_filename)

        np.save(save_path, cropped_data)

        print(f"  裁剪后形状: {cropped_data.shape}")
        print(f"  已保存: {save_path}")


if __name__ == "__main__":
    process_and_visualize_cfd()