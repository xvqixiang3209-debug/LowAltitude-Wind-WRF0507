import os
import glob
import re
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import rotate
from pathlib import Path

# ================= 配置区域 =================
folder_path = r"/data02/WRF_0507/Norm_tem_rot"
# save_dir = r"F:\AIUnet\dataset_fixed_mask\cfd_fixed_mask" 
save_dir = r"/data02/WRF_0507/cfddata" 
height_layer = 0  # 可视化的高度层

# 建立风向角度到矩阵旋转角度(逆时针为正)的映射
rotation_map = {
    '180': 0, '135': 45, '90': 90, '45': 135,
    '225': -45, '270': -90, '315': -135, '0': 180
}
# ============================================

def process_and_visualize_cfd():
    # 创建保存图片的文件夹和保存数据的文件夹
    plot_dir = os.path.join(folder_path, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    os.makedirs(save_dir, exist_ok=True)

    search_pattern = os.path.join(folder_path, "v*_LG_*angle_tem.npy")
    npy_files = glob.glob(search_pattern)

    if not npy_files:
        print("未找到匹配的 .npy 文件，请检查路径。")
        return

    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False

    for filepath in npy_files:
        filename = os.path.basename(filepath)
        
        match = re.search(r'_(\d+)angle_', filename)
        if not match:
            continue
            
        angle_str = match.group(1)
        if angle_str not in rotation_map:
            continue

        rot_angle = rotation_map[angle_str]
        
        # 1. 加载数据
        read = np.load(filepath)
        print(f"\n处理文件: {filename} | 原始形状: {read.shape} | 旋转角度: {rot_angle}°")

        # 2. 判断维度并执行旋转
        if read.ndim == 4:
            axes_to_rotate = (1, 2)
        elif read.ndim == 3:
            axes_to_rotate = (0, 1)
        else:
            print(f"不支持的数据维度 {read.ndim}，跳过。")
            continue

        if rot_angle != 0:
            rotated_data = rotate(read, rot_angle, axes=axes_to_rotate, reshape=False, order=1)
        else:
            rotated_data = read.copy()

        # 3. 提取中间 201x201 的部分 (X: 90~521, Y: 90~521)
        if rotated_data.ndim == 4:
            cropped_data = rotated_data[:3, 90:521, 90:521, :6]
        elif rotated_data.ndim == 3:
            cropped_data = rotated_data[90:521, 90:521, :6]

        # 4. 保存裁剪后的同名文件
        save_path = os.path.join(save_dir, filename)
        np.save(save_path, cropped_data )

if __name__ == "__main__":
    process_and_visualize_cfd()
