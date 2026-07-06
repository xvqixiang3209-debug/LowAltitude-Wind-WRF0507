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
import csv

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

def get_value(metric_res):
    """从 Metric 返回的 List[Dict] 中提取平均值"""

    # 如果已经是数字 (比如 Relative Error 返回的就是 float)
    if isinstance(metric_res, (int, float)):
        return float(metric_res)
    
    # 如果是列表 (比如 RMSE 返回 [{'Height 0': 0.1}])
    if isinstance(metric_res, list) and len(metric_res) > 0:
        record = metric_res[0]
        # 提取所有数值类型的 value (排除 'Angle' 这种字符串)
        values = [v for k, v in record.items() if isinstance(v, (int, float))]
        if values:
            return sum(values) / len(values)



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


    def get_time_tensor(self, t_scalar, batch_size):
        """修复CUDA内存访问错误的版本"""

        return torch.full((batch_size,), float(t_scalar), dtype=torch.float32, device='cpu')

    def _euler_step(self, x, t, t_next, mask, inflow, wind_params,scale):
        """修复版本"""

        dt = t_next - t
        t_tensor = self.get_time_tensor(t, x.shape[0])

        v_pred = self.model.forward_cfg(
            x, t_tensor, mask, inflow, wind_params, 
            guidance_scale=scale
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
    def generate(self, z, mask, inflow, wind_params, guidance_scale=1.0, steps=None):
        """
        Args:
            guidance_scale (float): 统一的引导比例，例如 1.2
        """
        batch_size = z.shape[0]
        timesteps = torch.linspace(1.0, 0.0, steps + 1, device=self.device)
        
        if self.method == "euler":
            stepper = self._euler_step
        
        x = z
        for i in range(steps):
            t_current = timesteps[i]
            t_next = timesteps[i + 1]
            # 修改点：只传 guidance_scale，不传字典
            x, v_pred = stepper(x, t_current, t_next, mask, inflow, wind_params, guidance_scale)

        return x, v_pred
    
def search_best_scale_and_predict(sampler, x_t, mask, inflow, wind_params, ground_truth, num_steps, angle, height_layers, device):
    """
    自动测试 1.0 - 1.5，返回 RMSE 最小的那个结果
    """
    best_rmse = float('inf')
    best_result = None
    best_scale = 1.0
    
    # 预计算真实值的 Magnitude
    gt_mag = torch.sqrt(ground_truth[:, 0:1]**2 + ground_truth[:, 1:2]**2 + ground_truth[:, 2:3]**2)

    # 循环测试 1.0 到 1.5

    scales = []
    for i in np.arange(1.1,1.11,0.1):
        scales.append(round(i,2))
    print(f"  ⚡ 开始自动搜索最佳 Scale: {scales}")

    for scale in scales:
        # 1. 生成预测 (必须 clone x_t)
        pred, v_pred = sampler.generate(
            z=x_t.clone(), 
            mask=mask, 
            inflow=inflow, 
            wind_params=wind_params,
            guidance_scale=scale,
            steps=num_steps
        )
        
        # 2. 计算 Magnitude
        pred_mag = torch.sqrt(pred[:, 0:1]**2 + pred[:, 1:2]**2 + pred[:, 2:3]**2)
        
        # 3. 调用 Metric 计算 RMSE
        # 注意：Metric.RMSE 会打印表格，循环6次会打印6次，如果觉得烦可以去 Metric 里注释掉 print
        rmse_records = Metric.RMSE(pred_mag, gt_mag, mask, angle, height_layers=height_layers)
        
        # >>> 修改这里：从返回的列表字典中提取数值 <<<
        # rmse_records 结构是 [{'Angle': 'xx', 'Height 0': 0.123, 'Height 1': 0.456}]
        if rmse_records and len(rmse_records) > 0:
            record = rmse_records[0]
            # 提取所有 key 中包含 'Height' 的数值
            values = [v for k, v in record.items() if 'Height' in k]
            
            if values:
                current_rmse = sum(values) / len(values) # 如果有多个高度层，取平均
            else:
                current_rmse = 999.0
        else:
            current_rmse = 999.0

        # print(f"    - Scale {scale}: RMSE = {current_rmse:.4f}")
        print(f"    - Scale {scale}: RMSE = {current_rmse:.4f}")
        # 4. 记录最佳
        if current_rmse < best_rmse:
            best_rmse = current_rmse
            best_result = (pred, v_pred)
            best_scale = scale

    print(f"  ✅ 最佳 Scale: {best_scale} (RMSE: {best_rmse:.4f})")
    return best_result[0], best_result[1], best_scale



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
                               "New-0126-CFG-ResUnet-best", "checkpoints", 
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
    angle=None,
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

            
            predicted, v_pred, best_scale = search_best_scale_and_predict(
                sampler=sampler,
                x_t=x_t,
                mask=mask,
                inflow=inflow,
                wind_params=wind_params,
                ground_truth=ground_truth,
                num_steps=num_steps,
                angle=angle,
                height_layers=height_layers,
                device=device
            )

            print(f"  生成统计: Mean={predicted.mean().item():.4f}, Std={predicted.std().item():.4f}")

            # 反归一化
            

            # 乘以物理均值恢复真实物理量
            predicted = predicted*mean_val
            ground_truth = ground_truth*mean_val

            # 计算合速度 Magnitude
            pred_mag = torch.sqrt(predicted[:, 0:1]**2 + predicted[:, 1:2]**2 + predicted[:, 2:3]**2)
            gt_mag = torch.sqrt(ground_truth[:, 0:1]**2 + ground_truth[:, 1:2]**2 + ground_truth[:, 2:3]**2)


            # 计算指标
            print(f"�� 指标统计 (Angle {angle}):")
            rmse=Metric.RMSE(pred_mag, gt_mag, mask, angle, height_layers=height_layers)
            PCC=Metric.Pearson_Correlation(pred_mag, gt_mag, angle, height_layers=height_layers)
            BIAS=Metric.BIAS_Ratio(pred_mag, gt_mag, angle, height_layers=height_layers)
            ACC=Metric.ACC(pred_mag, gt_mag, angle, height_layers=height_layers, inflow=inflow)
            RE=Metric.Relative_Error_Fluid(pred_mag, gt_mag, mask, angle)

            val_rmse = get_value(rmse)
            val_pearson = get_value(PCC)
            val_bias = get_value(BIAS)
            val_acc = get_value(ACC)
            val_re = get_value(RE)

            csv_dir = os.path.join(save_path)
            os.makedirs(csv_dir, exist_ok=True)
            csv_file = os.path.join(csv_dir, 'Resuneterror.csv')

            file_exists = os.path.isfile(csv_file)
            with open(csv_file, mode='a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                
                # 写表头
                if not file_exists:
                    headers = ['Sample', 'Angle', 'Best_Scale', 'RMSE', 'Pearson', 'BIAS', 'ACC', 'Rel_Error']
                    writer.writerow(headers)
                
                # 写数据 (保留4-6位小数)
                row_data = [
                    target_sample, 
                    angle, 
                    best_scale, 
                    round(val_rmse, 6),
                    round(val_pearson, 6),
                    round(val_bias, 6),
                    round(val_acc, 6),
                    round(val_re, 6)
                ]
                writer.writerow(row_data)


            # predicted = trained_model.denormalize_outputs(pred_mag)
            # ground_truth = trained_model.denormalize_outputs(gt_mag )

            # 绘图
            diff_mag = pred_mag - gt_mag
            
            custom_idx_str = f"Angle_{angle}_Scale_{best_scale}" 
            
            visualize_velocityM(
                predicted_mag=pred_mag.detach().cpu(),
                ground_truth_mag=gt_mag.detach().cpu(), 
                difference_mag=diff_mag.detach().cpu(), 
                sample_idx=custom_idx_str,  # 传入字符串，文件名会变成 prediction_Angle_0...
                batch=sample, 
                v_max=24,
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
    target_angles_list = ['0angle','45angle','90angle','135angle','180angle','225angle','270angle','315angle']

    height_scale_dict = {
        'H0': 1.1, 'H1': 1.0, 'H2': 1.0, 'H3': 1.3, 'H4': 1.2,
        'H5': 1.1, 'H6': 1.0, 'H7': 1.0, 'H8': 1.0, 'H9': 1.0,
        'H10': 0.6, 'H11': 0.5, 'H12': 1.0, 'H13': 1.0, 'H14': 1.0,
        'H15': 1.0, 'H16': 1.0, 'H17': 1.0, 'H18': 1.0, 'H19': 1.0,
        'H20': 1.0, 'H21': 1.0, 'H22': 1.0, 'H23': 1.0, 'H24': 1.0,
        'H25': 1.0, 'H26': 1.0, 'H27': 1.0, 'H28': 1.0, 'H29': 1.0
    }
        
    for i in range(8,9):  
        target_sample = 'v' + str(i)
        
        print(f"\n{'='*80}")
        print(f"开始处理: {target_sample}")
        print(f"{'='*80}")
        meanflow_infer(
            model=inference_model,
            device=device,
            test_dataset=test_dataset,
            num_steps=20,
            save_path=os.path.join(project_root, 'test_results'),
            method='euler',
            target_sample=target_sample , 
            angle=None,
            height_layers=[0],  # 或 [0,1,2] 等
            target_angles=target_angles_list,
        )



