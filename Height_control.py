import torch
import numpy as np
import os
import yaml
import sys
import importlib  
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import Metric
def visualize_velocityM(predicted_mag, ground_truth_mag, difference_mag, sample_idx, batch,v_max, save_dir=None,  height_layers=[0]):
    """可视化单个样本的预测结果
    
    Args:
        predicted_mag: 预测的风速大小，形状 (1, 1, 7, 201, 121)
        ground_truth_mag: 真实的风速大小，形状 (1, 1, 7, 201, 121)  
        difference_mag: 预测误差，形状 (1, 1, 7, 201, 121)
        sample_idx: 样本索引
        batch: 批次数据
        save_dir: 保存目录
        height_layers: 要显示的高度层列表，如 [0] 或 [0,1,2,3,4,5,6]
    """
    
    
    # 设置中文字体
    # plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False

    # 获取元数据
    wind_speed = "unknown"
    wind_direction = "unknown"
    mask = None

    if 'wind_speed' in batch:
        wind_speed = batch['wind_speed'][0] if isinstance(batch['wind_speed'], (list, tuple)) else batch['wind_speed']
    if 'wind_direction' in batch:
        wind_direction = batch['wind_direction'][0] if isinstance(batch['wind_direction'], (list, tuple)) else batch['wind_direction']
    if 'building_mask' in batch:
        mask = batch['building_mask'][0] if isinstance(batch['building_mask'], (list, tuple)) else batch['building_mask']

    # 移除批次维度和通道维度
    # 从 (1, 1, 7, 201, 121) 变成 (7, 201, 121)
    predicted_mag = predicted_mag.squeeze(0).squeeze(0)  # 移除批次和通道维度
    ground_truth_mag = ground_truth_mag.squeeze(0).squeeze(0)
    difference_mag = difference_mag.squeeze(0).squeeze(0)
    
    print(f"处理后的形状 - predicted: {predicted_mag.shape}, ground_truth: {ground_truth_mag.shape}, diff: {difference_mag.shape}")

    # 为每个高度层创建可视化
    for height_idx, height_layer in enumerate(height_layers):
        # 选择要显示的高度层
        predicted_np = predicted_mag[height_layer].numpy()  # 形状: (201, 121)
        ground_truth_np = ground_truth_mag[height_layer].numpy()  # 形状: (201, 121)
        difference_np = difference_mag[height_layer].numpy()  # 形状: (201, 121)

        print(f"高度层 {height_layer} 形状 - predicted: {predicted_np.shape}, ground_truth: {ground_truth_np.shape}")

        # 如果有mask，转换为numpy并选择相同的高度层
        if mask is not None:
            # 移除mask的批次维度
            if mask.dim() == 4:  # 形状 (1, 7, 201, 121)
                mask = mask.squeeze(0)  # 变成 (7, 201, 121)
            mask_np = mask[height_layer].cpu().numpy()  # 形状: (201, 121)
        else:
            mask_np = None

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # 预测的速度大小（叠加mask）
        vmin = min(predicted_np.min(), ground_truth_np.min())
        vmax = max(predicted_np.max(), ground_truth_np.max())

        # im1 = axes[0].imshow(predicted_np, cmap='jet', vmin=vmin, vmax=vmax)
        im1 = axes[0].imshow(predicted_np, cmap='jet', vmin=0, vmax=v_max)
        if mask_np is not None:
            # 创建明显的白色填充建筑区域
            building_overlay = np.zeros((*mask_np.shape, 4))  # RGBA数组
            building_overlay[mask_np == 1] = [1, 1, 1, 0.8]  # 白色，高不透明度
            building_overlay[mask_np == 0] = [0, 0, 0, 0]    # 透明背景
            axes[0].imshow(building_overlay)
            # 添加黑色边框
            axes[0].contour(mask_np, colors='black', linewidths=0.5)
        axes[0].set_title(f'Predicted (Height {height_layers})\nSpeed: {wind_speed}, Dir: {wind_direction}')
        plt.colorbar(im1, ax=axes[0])

        # 真实的速度大小（叠加mask）
        # im2 = axes[1].imshow(ground_truth_np, cmap='jet', vmin=vmin, vmax=vmax)
        im2 = axes[1].imshow(ground_truth_np, cmap='jet', vmin=0, vmax=v_max)
        if mask_np is not None:
            building_overlay = np.zeros((*mask_np.shape, 4))
            building_overlay[mask_np == 1] = [1, 1, 1, 0.8]  # 白色，高不透明度
            building_overlay[mask_np == 0] = [0, 0, 0, 0]
            axes[1].imshow(building_overlay)
            axes[1].contour(mask_np, colors='black', linewidths=0.5)
        axes[1].set_title(f'Ground Truth (Height {height_layers})')
        plt.colorbar(im2, ax=axes[1])

        # 误差（叠加mask）
        diff_max = max(abs(difference_np.min()), abs(difference_np.max()))
        # im3 = axes[2].imshow(difference_np, cmap='RdBu_r', vmin=-diff_max, vmax=diff_max)
        im3 = axes[2].imshow(difference_np, cmap='RdBu_r', vmin=0, vmax=v_max)
        if mask_np is not None:
            building_overlay = np.zeros((*mask_np.shape, 4))
            building_overlay[mask_np == 1] = [1, 1, 1, 0.8]  # 白色，高不透明度
            building_overlay[mask_np == 0] = [0, 0, 0, 0]
            axes[2].imshow(building_overlay)
            axes[2].contour(mask_np, colors='black', linewidths=0.5)
        axes[2].set_title(f'Error (Height {height_layers})')
        plt.colorbar(im3, ax=axes[2])

        plt.tight_layout()

        if save_dir:
            filename = f"prediction_{sample_idx+1}_speed{wind_speed}_dir{wind_direction}_height{height_layer}.png"
            filepath = os.path.join(save_dir, filename)
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            print(f"图片已保存: {filename}")

        # 显示图片
        plt.show()
        plt.close()

        # 打印统计信息
        print(f"样本 {sample_idx} 统计 (高度层 {height_layer}):")
        print(f"  预测速度大小 - 最小值: {predicted_np.min():.3f}, 最大值: {predicted_np.max():.3f}")
        print(f"  真实速度大小 - 最小值: {ground_truth_np.min():.3f}, 最大值: {ground_truth_np.max():.3f}")
        print(f"  预测误差 - 均值: {difference_np.mean():.3f}, 绝对值均值: {np.abs(difference_np).mean():.3f}")

        # 打印mask信息
        if mask_np is not None:
            building_ratio = mask_np.mean()
            print(f"  建筑mask - 建筑区域比例: {building_ratio:.3f} ({building_ratio*100:.1f}%)")
        print("-" * 50)

import torch
import numpy as np
import os
import yaml
import sys
import importlib
import matplotlib.pyplot as plt
import random
import pandas as pd 

project_root = r"/data02/AIUnet/wind_dierction_Tem_flowM" 
sys.path.append(project_root)

# 清除模型相关模块的缓存
if 'Mean_flow' in sys.modules:
    del sys.modules['Mean_flow']
if 'model' in sys.modules:
    del sys.modules['model']
if 'models.mean_flow.Mean_flow' in sys.modules:
    del sys.modules['models.mean_flow.Mean_flow']

# 重新导入
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import models.mean_flow.ResNet as FoldZ2D_Res
import model

importlib.reload(FoldZ2D_Res)
importlib.reload(model)

from dataprocess import WindDataset

def set_seed(seed=42):
    """设置所有随机种子以确保可复现性"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class FlowMatchingSampler:
    """
    基于 denoiser.py 逻辑封装的采样器。
    支持 Euler 和 Heun 两种 ODE 求解器。
    """
    def __init__(self, model, method='heun', device='cuda',verbose=False):
        """
        Args:
            model: 训练好的神经网络
            method: 'euler' (一阶, 快) 或 'heun' (二阶, 准)
            device: 运行设备
        """
        self.model = model
        self.method = method
        self.device = device
        self.verbose = verbose 

    def get_time_tensor(self, t_scalar, batch_size):
        """将标量时间转换为张量，适配模型输入"""
        return torch.full((batch_size,), t_scalar, device=self.device)
    
    def scale(self, x, height_layers, height_scale_dict):
        """根据高度层和字典生成adaptive scale tensor"""
        B, C, Z, H, W = x.shape
        
        # 创建scale列表，为每个高度层设置对应的scale值
        scale_list = []
        for i in range(Z):
            height_key = f'H{i}'
            if height_key in height_scale_dict:
                scale_list.append(height_scale_dict[height_key])
            else:
                scale_list.append(1.0)  # 默认值
        
        # 转换为张量，确保设备和数据类型正确
        scale_tensor = torch.tensor(scale_list, device=x.device, dtype=x.dtype)
        # 调整形状为 [1, 1, Z, 1, 1] 以便广播
        scale_tensor = scale_tensor.view(1, 1, Z, 1, 1)
        
        return scale_tensor


    def get_time_tensor(self, t_scalar, batch_size):
        """修复CUDA内存访问错误的版本"""

        return torch.full((batch_size,), float(t_scalar), dtype=torch.float32, device='cpu')

    def _euler_step(self, x, t, t_next, mask, inflow, wind_params, height_layers, height_scale_dict):
        """修复版本"""

        dt = t_next - t
        t_tensor = self.get_time_tensor(t, x.shape[0])

        adaptive_scale = self.scale(x, height_layers, height_scale_dict)

        v_pred = self.model.forward_cfg(
            x, t_tensor, mask, inflow, wind_params, 
            guidance_scale=adaptive_scale
        )
        # 修复dt_tensor创建
        dt_tensor = torch.scalar_tensor(dt, device=x.device, dtype=x.dtype)
        x_next = x + v_pred * dt_tensor
        
        return x_next, v_pred




    # def _heun_step(self, x, t, t_next, mask, inflow, wind_params):
    #     """
    #     改进欧拉步进 (Heun Step / 2nd order Runge-Kutta)
    #     精度比 Euler 高，适合物理场预测。
    #     """
    #     dt = t_next - t
    #     batch_size = x.shape[0]
    #     guidance_scale=1.6
    #     # 1. 计算当前点的斜率 (k1)
    #     t_tensor = self.get_time_tensor(t, batch_size)
    #     v_pred = self.model.forward_cfg(
    #         x, t_tensor, mask, inflow, wind_params, 
    #         guidance_scale # <--- 关键参数！试着调大这个值来消除鬼影
    #     )
        
    #     # 2. 试探性地走出一步 (Euler predictor)
    #     x_suggest = x + v_pred * dt
        
    #     # 3. 计算试探点处的斜率 (k2)
    #     t_next_tensor = self.get_time_tensor(t_next, batch_size)
    #     v_pred_next = self.model.forward_cfg(x_suggest, t_next_tensor, mask, inflow, wind_params) 

    #     v_pred_next  = self.model.forward_cfg(
    #         x_suggest, t_next_tensor, mask, inflow, wind_params,
    #         guidance_scale  # <--- 关键参数！试着调大这个值来消除鬼影
    #     )
        
    #     # 4. 取平均斜率进行更新 (Corrector)
    #     x_next = x + (v_pred + v_pred_next) / 2.0 * dt

    #     v_pred=(v_pred + v_pred_next) / 2.0
        
    #     return x_next,v_pred

    @torch.no_grad()
    def generate(self, z, mask, inflow, wind_params, height_layers, height_scale_dict, steps=50):
        """
        Args:
            height_layers: 要处理的高度层列表
            height_scale_dict: 高度scale字典
        """
        batch_size = z.shape[0]
        timesteps = torch.linspace(1.0, 0.0, steps + 1, device=self.device)
        
        if self.method == "euler":
            stepper = self._euler_step
        
        x = z
        
        for i in range(steps):
            t_current = timesteps[i]
            t_next = timesteps[i + 1]
            # 传入height_layers和字典
            x, v_pred = stepper(x, t_current, t_next, mask, inflow, wind_params, 
                            height_layers, height_scale_dict)

        print("Pred_x_mean", x.mean().item(), " std", x.std().item())
        return x, v_pred

def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

device = get_device()

# 2. 加载配置 (保持原逻辑)
config_path = os.path.join(project_root, 'config', 'meanflow.yaml')
with open(config_path, 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

model_args = config['model_args']
data_args = config['data_args']

# 3. 加载 Checkpoint (保持原逻辑)
save_root = r"/data02/AIUnet/" 
checkpoint_path = os.path.join(save_root, "Tem_logs", "meanflow", "AI-CFD", 
                               "New-0126-CFG-ResUnet", "checkpoints", 
                               "epoch=387-val_loss=0.2466.ckpt")


checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
trained_model = model.WindModel(model_args=model_args, data_args=data_args)

# State Dict 清洗逻辑 (保持原逻辑)
def clean_state_dict(state_dict):
    cleaned = {}
    for k, v in state_dict.items():
        new_key = k
        prefixes = ['_orig_mod.', 'model.', 'module.']
        for prefix in prefixes:
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix):]
        cleaned[new_key] = v
    return cleaned

state_dict = checkpoint.get('state_dict', checkpoint.get('model_state_dict', checkpoint))

cleaned_state_dict = clean_state_dict(state_dict) # 清洗键名
trained_model.model.load_state_dict(cleaned_state_dict, strict=True)
print("✅ 成功！权重完美匹配，随机性已消除。")

trained_model.setup(stage='test')
trained_model.to(device).eval()

# 5. 提取内部模型 (保持原逻辑)
inference_model = getattr(trained_model, 'model', trained_model)
inference_model.to(device).eval()

# 6. 加载数据 (保持原逻辑)
dataset_data_args = data_args.copy()
dataset_data_args['verbose'] = False
test_dataset = WindDataset(
    data_dir=data_args['base_path'],
    data_args={**data_args, 'verbose': False},
    split='test'
)

# =========================================================================
# [MODIFIED] 更新后的推理函数 meanflow_infer
# =========================================================================
def meanflow_infer(
    model,
    device,
    test_dataset,
    num_steps,
    save_path,
    method,
    height_scale_dict,  # 替换原来的 scale_a, scale_b
    height_layers=None,
    target_sample=None,
    target_angles=None,
):
    

    set_seed(42)
    os.makedirs(save_path, exist_ok=True)
    # =========================================================
    json_path = '/data02/AIUnet/dataset3D_Tem/mean_velocities.json'
    import json
    with open(json_path, 'r') as f:
        mean_vel_dict = json.load(f)
        mean_val = mean_vel_dict[target_sample]

    # =========================================================

    model.eval()
    sampler = FlowMatchingSampler(model, method=method, device=device)
    
    # 1. �� 搜索并建立 角度 -> 索引 的映射
    print(f"正在搜索 {target_sample} 的特定角度样本: {target_angles} ...")
    angle_to_idx = {}
    
    for i in range(len(test_dataset)):
        sample = test_dataset[i]
        if sample['wind_condition'] == target_sample:
            # 获取当前样本的角度（转为int比较，防止浮点误差）
            current_angle = sample['angle']
            if current_angle in target_angles:
                angle_to_idx[current_angle] = i
    
    
    # 3. �� 按照指定角度顺序进行推理
    with torch.no_grad():
        for angle in target_angles:
            if angle not in angle_to_idx:
                continue
                
            idx = angle_to_idx[angle]
            sample = test_dataset[idx]
            
            print(f"\n{'='*80}")
            print(f"�� 正在推理: {target_sample} | 角度: {angle}°")
            
            # 准备数据
            mask = sample['building_mask'].unsqueeze(0).to(device)   # [1, 1, Z, H, W]
            inflow = sample['inflow'].unsqueeze(0).to(device)         # [1, 2]
            ground_truth = sample['target'].unsqueeze(0).to(device)   # [1, 3, Z, H, W]
            wind_params = sample['wind_params'].unsqueeze(0).to(device)
            
            # 确保连续性
            mask = mask.contiguous()
            inflow = inflow.contiguous()
            ground_truth = ground_truth.contiguous()

            x_t= torch.randn_like(ground_truth).to(device)
            
            
            # 生成
            predicted, v_pred = sampler.generate(
                z=x_t, 
                mask=mask, 
                inflow=inflow, 
                wind_params=wind_params,
                steps=num_steps,
                height_layers=height_layers,      # 传入高度层列表
                height_scale_dict=height_scale_dict  # 传入scale字典
            )

            print(f"  生成统计: Mean={predicted.mean().item():.4f}, Std={predicted.std().item():.4f}")

            # 反归一化
            

            # 乘以物理均值恢复真实物理量
            predicted = predicted
            ground_truth = ground_truth

            # 计算合速度 Magnitude
            pred_mag = torch.sqrt(predicted[:, 0:1]**2 + predicted[:, 1:2]**2 + predicted[:, 2:3]**2)
            gt_mag = torch.sqrt(ground_truth[:, 0:1]**2 + ground_truth[:, 1:2]**2 + ground_truth[:, 2:3]**2)


            # 计算指标
            print(f"�� 指标统计 (Angle {angle}):")
            Metric.RMSE(pred_mag, gt_mag, mask, angle, height_layers=height_layers)
            Metric.Pearson_Correlation(pred_mag, gt_mag, angle, height_layers=height_layers)
            Metric.BIAS_Ratio(pred_mag, gt_mag, angle, height_layers=height_layers)
            Metric.ACC(pred_mag, gt_mag, angle, height_layers=height_layers, inflow=inflow)
            Metric.Relative_Error_Fluid(pred_mag, gt_mag, mask, angle)


            # predicted = trained_model.denormalize_outputs(pred_mag)
            # ground_truth = trained_model.denormalize_outputs(gt_mag )

            # 绘图
            diff_mag = pred_mag - gt_mag
            
            # 修改 sample_idx 参数，使其在保存图片时文件名包含角度
            # 这里稍微 hack 一下 visualize_velocityM 的 sample_idx 参数，或者你也可以修改 visualize_velocityM
            # 假设 visualize_velocityM 内部用 f"prediction_{sample_idx+1}..." 命名
            # 我们传入一个带角度的标识
            custom_idx_str = f"Angle_{angle}" 
            
            visualize_velocityM(
                predicted_mag=pred_mag.detach().cpu(),
                ground_truth_mag=gt_mag.detach().cpu(), 
                difference_mag=diff_mag.detach().cpu(), 
                sample_idx=custom_idx_str,  # 传入字符串，文件名会变成 prediction_Angle_0...
                batch=sample, 
                v_max=1.5,
                save_dir=None,
                height_layers=height_layers
            )           
            

# 运行
if __name__ == "__main__":
    device = torch.device('cpu')
    
    # 将已训练的模型移到CPU
    trained_model.to(device).eval()
    inference_model = getattr(trained_model, 'model', trained_model)
    inference_model.to(device).eval()
    target_angles_list = ['225angle','180angle','135angle','90angle']

    # 添加高度scale字典
    height_scale_dict = {
        'H0': 1.1, 'H1': 1.0, 'H2': 1.0, 'H3': 1.3, 'H4': 1.2,
        'H5': 1.1, 'H6': 1.0, 'H7': 1.0, 'H8': 1.0, 'H9': 1.0,
        'H10': 0.6, 'H11': 0.5, 'H12': 1.0, 'H13': 1.0, 'H14': 1.0,
        'H15': 1.0, 'H16': 1.0, 'H17': 1.0, 'H18': 1.0, 'H19': 1.0,
        'H20': 1.0, 'H21': 1.0, 'H22': 1.0, 'H23': 1.0, 'H24': 1.0,
        'H25': 1.0, 'H26': 1.0, 'H27': 1.0, 'H28': 1.0, 'H29': 1.0
    }

    angle_scale_dict={
        '0angle': 1.0,
        '45angle': 1.0,
        '90angle': 1.0,
        '135angle': 1.0,
        '180angle': 1.0,
        '225angle': 1.0,
        '270angle': 1.0,
        '315angle': 1.0
    }
    
    meanflow_infer(
        model=inference_model,
        device=device,
        test_dataset=test_dataset,
        num_steps=20,
        save_path=os.path.join(project_root, 'test_results'),
        method='euler',
        height_scale_dict=height_scale_dict,  # 传入字典
        target_sample='v8', 
        height_layers=[2],  # 或 [0,1,2] 等
        target_angles=target_angles_list,
    )
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ================================
# 1. 保持不变的基础组件
# ================================
class EfficientAttention3D(nn.Module):
    """高效的局部窗口注意力 (保持不变)"""
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(channels, channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv3d(channels // reduction, channels, 1),
            nn.Sigmoid()
        )
        self.spatial_attn = nn.Sequential(
            nn.Conv3d(channels, channels // 2, 1),
            nn.GroupNorm(min(8, channels // 2), channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv3d(channels // 2, channels // 2, kernel_size=(1, 3, 3), padding=(0, 1, 1), groups=channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv3d(channels // 2, channels, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x, mask=None):
        x = x * self.channel_attn(x)
        x = x * self.spatial_attn(x)
        return x

class TimeEmbedding(nn.Module):
    """时间编码 (保持不变)"""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim)
        )
    
    def forward(self, t):
        if t.dim() == 0: t = t.unsqueeze(0)
        half_dim = self.dim // 2
        emb = math.log(10000) / max(half_dim - 1, 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = (t * 1000)[:, None] * emb[None, :]
        emb = torch.cat([emb.sin(), emb.cos()], dim=-1)
        if self.dim % 2 == 1: emb = F.pad(emb, (0, 1))
        return self.mlp(emb)


class WindConditionEmbedding(nn.Module):
    """
    方案B：显式编码高度和风向信息
    
    输入:
        wind_params: [B, 2, H_layers, H, W]
            - Channel 0: inflow 场
            - Channel 1: angle_mask
    
    输出:
        [B, embed_dim, H_layers, H, W] - 包含高度和风向信息的特征
    """
    def __init__(self, wind_param_dim, embed_dim=128, height_layers=8):
        super().__init__()
        self.height_layers = height_layers
        self.embed_dim = embed_dim
        
        # ========== 1. 空间特征编码 ==========
        # 从 wind_params 提取局部空间特征
        self.spatial_embed = nn.Sequential(
            nn.Conv3d(wind_param_dim, embed_dim // 2, kernel_size=3, padding=1),
            nn.GroupNorm(min(8, embed_dim // 2), embed_dim // 2),
            nn.SiLU(),
            
            nn.Conv3d(embed_dim // 2, embed_dim // 2, kernel_size=3, padding=1),
            nn.GroupNorm(min(8, embed_dim // 2), embed_dim // 2),
            nn.SiLU(),
        )
        
        # ========== 2. 高度编码（Z-Embedding）==========
        # 可学习的位置编码，每个高度层有独立的特征向量
        # 类似 Transformer 的 positional encoding，但是可学习的
        self.height_embed = nn.Parameter(
            torch.randn(1, embed_dim // 4, height_layers, 1, 1) * 0.02
        )
        # 形状: [1, 32, 8, 1, 1]
        # 含义: 为 8 个高度层各自学习一个 32 维的特征向量
        
        # ========== 3. 风向编码 ==========
        # 从 angle_mask 提取全局风向信息
        self.angle_encoder = nn.Sequential(
            # 先池化到每个高度层的全局特征
            nn.AdaptiveAvgPool3d((height_layers, 4, 4)),  # 保留高度，压缩空间
            nn.Conv3d(1, embed_dim // 4, kernel_size=3, padding=1),
            nn.GroupNorm(min(4, embed_dim // 4), embed_dim // 4),
            nn.SiLU(),
            nn.Conv3d(embed_dim // 4, embed_dim // 4, kernel_size=3, padding=1),
            nn.SiLU()
        )
        
        # ========== 4. 融合层 ==========
        # 将空间特征、高度编码、风向编码融合
        fusion_channels = embed_dim // 2 + embed_dim // 4 + embed_dim // 4  # = embed_dim
        self.fusion = nn.Sequential(
            nn.Conv3d(fusion_channels, embed_dim, kernel_size=1),
            nn.GroupNorm(min(8, embed_dim), embed_dim),
            nn.SiLU()
        )
    
    def forward(self, wind_params):
        """
        Args:
            wind_params: [B, 2, H_layers, H, W]
        Returns:
            [B, embed_dim, H_layers, H, W]
        """
        B, C, Z, H, W = wind_params.shape
        
        # ========== 1. 提取空间特征 ==========
        spatial_feat = self.spatial_embed(wind_params)  # [B, embed_dim//2, Z, H, W]
        
        # ========== 2. 添加高度编码 ==========
        # 将可学习的高度编码广播到 batch 和空间维度
        height_feat = self.height_embed.expand(B, -1, -1, H, W)  # [B, embed_dim//4, Z, H, W]
        
        # ========== 3. 提取风向编码 ==========
        # 从 angle_mask (Channel 1) 提取风向信息
        angle_mask = wind_params[:, 1:2]  # [B, 1, Z, H, W]
        angle_feat = self.angle_encoder(angle_mask)  # [B, embed_dim//4, Z, 4, 4]
        
        # 将风向特征上采样到原始空间分辨率
        angle_feat = F.interpolate(
            angle_feat, 
            size=(Z, H, W), 
            mode='trilinear', 
            align_corners=True
        )  # [B, embed_dim//4, Z, H, W]
        
        # ========== 4. 融合所有特征 ==========
        # 拼接: 空间 + 高度 + 风向
        combined = torch.cat([spatial_feat, height_feat, angle_feat], dim=1)
        # [B, embed_dim//2 + embed_dim//4 + embed_dim//4, Z, H, W]
        # = [B, embed_dim, Z, H, W]
        
        # 通过卷积融合
        output = self.fusion(combined)  # [B, embed_dim, Z, H, W]
        
        return output


# ================================
#  修改点 2: 支持空间调制的卷积块
# ================================
class AttentionConvBlock3D(nn.Module):
    """
    3D 卷积 + 注意力 + 空间/全局混合调制
    """
    def __init__(self, in_ch, out_ch, time_dim, wind_dim, use_attention=True, dropout=0.1):
        super().__init__()
        
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        
        self.norm1 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.norm2 = nn.GroupNorm(min(8, out_ch), out_ch)
        
        #  拆分投影层
        # 1. 时间投影 (全局 -> 向量)
        self.time_proj = nn.Sequential(
            nn.Linear(time_dim, out_ch * 2),
            nn.SiLU()
        )
        
        # 2. 风场投影 (空间 -> 空间张量)
        # 使用 1x1 卷积将 wind_dim 映射到 out_ch * 2
        self.wind_proj = nn.Sequential(
            nn.Conv3d(wind_dim, out_ch * 2, kernel_size=1),
            nn.SiLU()
        )
        
        self.use_attention = use_attention
        if use_attention:
            self.attn = EfficientAttention3D(out_ch)
        
        self.act = nn.SiLU()
        self.dropout = nn.Dropout3d(dropout)
        self.shortcut = nn.Conv3d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
    
    def forward(self, x, t_emb, wind_emb_spatial, mask=None):
        """
        Args:
            x: [B, C, Z, H, W]
            t_emb: [B, time_dim] (全局)
            wind_emb_spatial: [B, wind_dim, Z, H, W] (空间，必须与 x 尺寸一致)
        """
        B, C, Z, H, W = x.shape
        
        # 1. 处理时间条件 (Global)
        # [B, time_dim] -> [B, out_ch*2]
        time_cond = self.time_proj(t_emb)
        time_scale, time_shift = time_cond.chunk(2, dim=1)
        # 广播到空间维度: [B, C, 1, 1, 1]
        time_scale = time_scale.view(B, -1, 1, 1, 1)
        time_shift = time_shift.view(B, -1, 1, 1, 1)
        
        # 2. 处理风场条件 (Spatial)
        # [B, wind_dim, Z, H, W] -> [B, out_ch*2, Z, H, W]
        wind_cond = self.wind_proj(wind_emb_spatial)
        wind_scale, wind_shift = wind_cond.chunk(2, dim=1)
        
        # 3. 融合条件 (Add)
        # 最终的 scale/shift 是全局时间和局部风场的叠加
        scale = time_scale + wind_scale
        shift = time_shift + wind_shift
        
        # --- Block Forward ---
        h = self.conv1(x)
        h = self.norm1(h)
        h = h * (1 + scale) + shift # AdaGN
        h = self.act(h)
        h = self.dropout(h)
        
        if self.use_attention:
            h = h + self.attn(h, mask)
        
        h = self.conv2(h)
        h = self.norm2(h)
        h = h * (1 + scale) + shift # 复用调制
        
        return self.act(h + self.shortcut(x))

# ================================
#  修改点 3: 主模型逻辑调整
# ================================
class UNet3DAttention(nn.Module):
    def __init__(
        self,
        input_size=3,
        output_size=3,
        base_channels=64,
        depth=4,
        dropout_rate=0.1,
        time_dim=128,
        wind_dim=128,
        height_layers=1,
        wind_param_dim=None 
    ):
        super().__init__()
        self.height_layers = height_layers
            
        self.time_embed = TimeEmbedding(time_dim)
        
        #  使用新的空间风场编码器
        self.wind_embed = WindConditionEmbedding(
            wind_param_dim=wind_param_dim if wind_param_dim else 2,
            embed_dim=wind_dim,
            height_layers=height_layers 
        )

        unet_in = input_size + 1 + 3 # x + mask + inflow
        unet_out = output_size
        
        self.enc_blocks = nn.ModuleList()
        channels = [base_channels * (2**i) for i in range(depth)]
        
        # Encoder
        self.enc_blocks.append(
            AttentionConvBlock3D(unet_in, channels[0], time_dim, wind_dim, 
                                use_attention=False, dropout=dropout_rate)
        )
        for i in range(1, depth):
            use_attn = (i == depth - 1)
            self.enc_blocks.append(
                AttentionConvBlock3D(channels[i-1], channels[i], time_dim, wind_dim,
                                    use_attention=use_attn, dropout=dropout_rate)
            )
        
        self.pool = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        
        # Decoder
        self.up_blocks = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        for i in range(depth-1, 0, -1):
            self.up_blocks.append(
                nn.ConvTranspose3d(channels[i], channels[i-1], kernel_size=(1, 2, 2), stride=(1, 2, 2))
            )
            self.dec_blocks.append(
                AttentionConvBlock3D(channels[i-1]*2, channels[i-1], time_dim, wind_dim,
                                    use_attention=False, dropout=dropout_rate)
            )
        
        self.out_conv = nn.Conv3d(channels[0], unet_out, 1)
    
    def forward(self, x_t, t, mask, inflow, wind_params):
        """
        Args:
            x_t: [B, 3, Z, H, W]
            t: [B]
            mask: [B, 1, Z, H, W]
            inflow: [B, 3, Z, H, W]
            wind_params: [B, wind_param_dim, Z, H, W]  <--  注意这里是 5D 张量
        """
        B, C, Z, H, W = x_t.shape
        if mask.dim() == 4: mask = mask.unsqueeze(1)
        
        x = torch.cat([x_t, mask, inflow], dim=1)
        
        # 1. 编码条件
        t_emb = self.time_embed(t) # [B, time_dim]
        wind_emb_spatial = self.wind_embed(wind_params) # [B, wind_dim, Z, H, W]
        
        # 2. Encoder
        enc_feats = []
        for i, block in enumerate(self.enc_blocks):
            if i == 0:
                # 第一层，直接使用原始尺寸的风场特征
                feat = block(x, t_emb, wind_emb_spatial, mask)
            else:
                pooled_feat = self.pool(enc_feats[-1])
                
                #  关键：将风场特征插值到当前层的大小
                current_wind = F.interpolate(
                    wind_emb_spatial, 
                    size=pooled_feat.shape[-3:], # (Z, H_curr, W_curr)
                    mode='trilinear', 
                    align_corners=True
                )
                
                feat = block(pooled_feat, t_emb, current_wind, mask)
            enc_feats.append(feat)
        
        # 3. Decoder
        dec = enc_feats[-1]
        for i, (up, dec_block) in enumerate(zip(self.up_blocks, self.dec_blocks)):
            dec = up(dec)
            enc = enc_feats[-(i+2)]
            
            if dec.shape[-3:] != enc.shape[-3:]:
                dec = F.interpolate(dec, size=enc.shape[-3:], mode='trilinear', align_corners=True)
            
            #  关键：解码器也要插值风场特征
            current_wind = F.interpolate(
                wind_emb_spatial,
                size=dec.shape[-3:],
                mode='trilinear',
                align_corners=True
            )
            
            dec = torch.cat([dec, enc], dim=1)
            dec = dec_block(dec, t_emb, current_wind, mask)
        
        if dec.shape[-3:] != (Z, H, W):
            dec = F.interpolate(dec, size=(Z, H, W), mode='trilinear', align_corners=True)
        
        return self.out_conv(dec)

    def forward_cfg(self, x, t, mask, inflow, wind_params, guidance_scale=1.0):

        #rescale_phi =0.0，，不缩放噪点值，rescale=1.0, 完全缩放噪点值

        v_cond = self.forward(x, t, mask, inflow, wind_params)
        
        if isinstance(guidance_scale, torch.Tensor):
            if torch.all(guidance_scale == 1.0):
                return v_cond
        elif guidance_scale == 1.0:  # 标量情况
            return v_cond
            
        # 2. Unconditional
        mask_uncond = torch.zeros_like(mask)
        inflow_uncond = torch.zeros_like(inflow)
        wind_params_uncond = torch.zeros_like(wind_params)
        
        v_uncond = self.forward(x, t, mask_uncond, inflow_uncond, wind_params_uncond)

        if isinstance(guidance_scale, torch.Tensor):
            guidance_scale = guidance_scale.view(1, 1,-1, 1, 1)  
        
        v_cfg = v_uncond + guidance_scale * (v_cond - v_uncond)
            
        return v_cfg

告诉我应该修改哪里，不要重写代码。我可以单独写一个函数或者模块实现这个功能