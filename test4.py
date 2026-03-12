#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试脚本：测试所有保存的模型，生成指标和图片，并创建比较表格
根据训练轮数保存对应的指标和生成的图片，最终在表格中比较所有模型
"""

import numpy as np
import torch
import os
import re
import pickle
from PIL import Image
import torchvision.transforms as transforms
from collections import OrderedDict
from torch.autograd import Variable
from cyclegan_model import CycleGAN
from options.train_options import TrainOptions
from util.metrics import PSNR, SSIM
from util import util
import matplotlib.pyplot as plt
from predata.datasets_processing import TrainingData
from tqdm import tqdm

# 统一GPU配置 - 从配置文件读取（如果命令行没有指定）
import gpu_config  # 这会自动设置 CUDA_VISIBLE_DEVICES

if torch.cuda.is_available():
    torch.cuda.set_device(gpu_config.PYTORCH_GPU_ID)
    print(f"✓ 使用GPU {gpu_config.PYTORCH_GPU_ID} (物理GPU {gpu_config.PHYSICAL_GPU_ID}): {torch.cuda.get_device_name(gpu_config.PYTORCH_GPU_ID)}")
else:
    print("警告: CUDA不可用，将使用CPU（测试会很慢）")


def save_cyclegan_comparison(model, real_A_input, real_B_input, save_dir, epoch, sample_idx):
    """
    保存CycleGAN完整循环对比图
    布局：
    第一行：输入的快速染色图 | 生成的石蜡染色图 | 重建的快速染色图
    第二行：重建的石蜡染色图 | 生成的快速染色图 | 输入的石蜡染色图（真实值）
    
    参数:
        model: 模型对象
        real_A_input: 输入的快速染色图像 tensor (B, 3, H, W)
        real_B_input: 输入的石蜡染色图像 tensor (B, 3, H, W)
        save_dir: 保存目录
        epoch: epoch编号
        sample_idx: 样本索引
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # 尝试获取CycleGAN的重建图像
    # 如果模型有这些属性，说明是CycleGAN
    has_cyclegan = hasattr(model, 'rec_A') and hasattr(model, 'rec_B') and hasattr(model, 'fake_A') and hasattr(model, 'fake_B')
    
    if has_cyclegan:
        # CycleGAN模型，使用已有的重建图像
        # A -> B: fake_B (生成的石蜡染色图)
        # B -> A: fake_A (生成的快速染色图)
        # A -> B -> A: rec_A (重建的快速染色图)
        # B -> A -> B: rec_B (重建的石蜡染色图)
        generated_paraffin = model.fake_B  # A->B: 生成的石蜡染色图
        generated_fast = model.fake_A  # B->A: 生成的快速染色图
        reconstructed_fast = model.rec_A  # A->B->A: 重建的快速染色图
        reconstructed_paraffin = model.rec_B  # B->A->B: 重建的石蜡染色图
    else:
        # 普通GAN模型，需要手动计算重建（如果可能）
        # 对于普通GAN，我们只能显示部分图像
        if hasattr(model, 'result_rgb'):
            generated_paraffin = model.result_rgb  # A->B: 生成的石蜡染色图
        else:
            generated_paraffin = real_B_input  # 如果没有，使用输入代替
        # 如果没有反向生成器，重建图像使用输入的图像代替
        generated_fast = real_A_input  # 使用输入的快速染色图
        reconstructed_fast = real_A_input  # 使用输入的快速染色图
        reconstructed_paraffin = generated_paraffin  # 使用生成的石蜡染色图代替
    
    # 准备输入的快速染色图（3通道RGB）
    input_fast_display = real_A_input  # 3通道RGB
    
    # 将所有图像归一化到[0, 1]范围
    def normalize_tensor(t):
        """归一化图像到[0, 1]范围，处理[-1, 1]和[0, 1]两种情况
        使用百分位数归一化以增强对比度，避免极值影响
        """
        # 先clamp到合理范围
        img_clamped = torch.clamp(t, -1, 1)
        
        # 检查是否在[-1, 1]范围
        min_val = img_clamped.min().item()
        if min_val < 0:
            # 从[-1, 1]转换到[0, 1]
            img_temp = (img_clamped + 1) / 2
        else:
            # 已经在[0, 1]范围
            img_temp = img_clamped
        
        # 使用百分位数归一化以增强对比度，避免极值影响
        img_np = img_temp.cpu().numpy().flatten()
        lower_val = np.percentile(img_np, 1)
        upper_val = np.percentile(img_np, 99)
        if upper_val > lower_val:
            img_normalized = (img_temp - lower_val) / (upper_val - lower_val + 1e-8)
            img_normalized = torch.clamp(img_normalized, 0, 1)
        else:
            img_normalized = img_temp
        
        return torch.clamp(img_normalized, 0, 1)
    
    # 归一化所有图像
    input_fast = normalize_tensor(input_fast_display)
    gen_paraffin = normalize_tensor(generated_paraffin)
    rec_fast = normalize_tensor(reconstructed_fast)
    rec_paraffin = normalize_tensor(reconstructed_paraffin)
    gen_fast = normalize_tensor(generated_fast)
    input_paraffin = normalize_tensor(real_B_input)
    
    # 转换为numpy数组
    def tensor_to_np(t):
        """转换为numpy数组（3通道RGB图像）
        """
        t_np = t.cpu().float().numpy()
        t_np = np.transpose(t_np, (0, 2, 3, 1))  # (B, C, H, W) -> (B, H, W, C)
        img = t_np[0]
        img = np.clip(img, 0, 1)
        
        # 确保是3通道RGB图像
        if len(img.shape) == 2:
            img = np.stack([img, img, img], axis=-1)
        elif img.shape[2] == 1:
            img = np.repeat(img, 3, axis=2)
        elif img.shape[2] > 3:
            # 如果通道数大于3，只取前3个通道
            img = img[:, :, :3]
        
        return (img * 255).astype(np.uint8)
    
    # 转换为numpy数组（所有都是3通道RGB）
    img_input_fast = tensor_to_np(input_fast)
    img_gen_paraffin = tensor_to_np(gen_paraffin)
    img_rec_fast = tensor_to_np(rec_fast)
    img_rec_paraffin = tensor_to_np(rec_paraffin)
    img_gen_fast = tensor_to_np(gen_fast)
    img_input_paraffin = tensor_to_np(input_paraffin)
    
    # 创建2x3的对比图
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # First row: Input Fast Stain | Generated Paraffin | Reconstructed Fast Stain
    axes[0, 0].imshow(img_input_fast)
    axes[0, 0].set_title('Input Fast Stain\n(快速染色)', fontsize=12)
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(img_gen_paraffin)
    axes[0, 1].set_title('Generated Paraffin\n(A → B)', fontsize=12)
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(img_rec_fast)
    axes[0, 2].set_title('Reconstructed Fast Stain\n(A → B → A)', fontsize=12)
    axes[0, 2].axis('off')
    
    # Second row: Reconstructed Paraffin | Generated Fast Stain | Input Paraffin (Ground Truth)
    axes[1, 0].imshow(img_rec_paraffin)
    axes[1, 0].set_title('Reconstructed Paraffin\n(B → A → B)', fontsize=12)
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(img_gen_fast)
    axes[1, 1].set_title('Generated Fast Stain\n(B → A)', fontsize=12)
    axes[1, 1].axis('off')
    
    axes[1, 2].imshow(img_input_paraffin)
    axes[1, 2].set_title('Input Paraffin\n(Ground Truth)', fontsize=12)
    axes[1, 2].axis('off')
    
    plt.suptitle(f'CycleGAN Full Cycle Comparison - Epoch {epoch}, Sample {sample_idx+1}', 
                 fontsize=14, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    # 保存图片
    comparison_path = os.path.join(save_dir, f'sample_{sample_idx+1}_cyclegan_comparison.png')
    plt.savefig(comparison_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved CycleGAN comparison image: {comparison_path}")


def save_input_image(input_img_tensor, save_dir, epoch, sample_idx):
    """
    保存输入的快速染色图像（RGB图）
    
    参数:
        input_img_tensor: 输入图像的tensor (B, C, H, W)，范围应该在[0, 1]或[-1, 1]
        save_dir: 保存目录
        epoch: epoch编号
        sample_idx: 样本索引
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # 使用百分位数归一化，与save_images保持一致
    def percentile_normalize(img_tensor, lower_percentile=1, upper_percentile=99):
        """使用百分位数归一化，避免极值影响"""
        # 先转换到[0, 1]
        img_min = img_tensor.min().item()
        if img_min < 0:
            img_temp = torch.clamp((img_tensor + 1) / 2, 0, 1)
        elif img_tensor.max().item() > 1:
            img_temp = torch.clamp(img_tensor, 0, 1)
        else:
            img_temp = torch.clamp(img_tensor, 0, 1)
        
        # 计算百分位数
        img_np = img_temp.cpu().numpy().flatten()
        lower_val = np.percentile(img_np, lower_percentile)
        upper_val = np.percentile(img_np, upper_percentile)
        
        if upper_val > lower_val:
            # 使用百分位数归一化
            img_normalized = (img_temp - lower_val) / (upper_val - lower_val + 1e-8)
            img_normalized = torch.clamp(img_normalized, 0, 1)
        else:
            img_normalized = img_temp
        
        return img_normalized
    
    # 归一化输入图像
    input_rgb_clamped = percentile_normalize(input_img_tensor)
    
    # 转换为numpy数组用于保存
    input_np = input_rgb_clamped.cpu().float().numpy()
    
    # 转换维度 (B, C, H, W) -> (B, H, W, C)
    input_np = np.transpose(input_np, (0, 2, 3, 1))
    
    # 保存输入的图片
    input_img = input_np[0]
    input_img = np.clip(input_img, 0, 1)
    input_img = (input_img * 255).astype(np.uint8)
    input_pil = Image.fromarray(input_img)
    input_path = os.path.join(save_dir, f'sample_{sample_idx+1}_input.png')
    input_pil.save(input_path)
    print(f"Saved input image: {input_path}")


def save_images(gen_img_tensor, real_img_tensor, save_dir, epoch, sample_idx, psnr_value=None, ssim_value=None):
    """
    保存生成和真实图像（模块化函数，确保所有地方保存图片时颜色一致）
    
    参数:
        gen_img_tensor: 生成图像的tensor (B, C, H, W)，范围应该在[0, 1]或[-1, 1]
        real_img_tensor: 真实图像的tensor (B, C, H, W)，范围应该在[0, 1]或[-1, 1]
        save_dir: 保存目录
        epoch: epoch编号
        sample_idx: 样本索引
        psnr_value: PSNR值（可选，用于对比图标题）
        ssim_value: SSIM值（可选，用于对比图标题）
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # 对生成图像和真实图像：都先转换到[0, 1]，然后使用百分位数归一化
    # 使用百分位数归一化（2%和98%）可以避免极值影响，使归一化更稳定
    
    def percentile_normalize(img_tensor, lower_percentile=2, upper_percentile=98):
        """使用百分位数归一化，避免极值影响"""
        # 先转换到[0, 1]
        img_min = img_tensor.min().item()
        if img_min < 0:
            img_temp = torch.clamp((img_tensor + 1) / 2, 0, 1)
        elif img_tensor.max().item() > 1:
            img_temp = torch.clamp(img_tensor, 0, 1)
        else:
            img_temp = torch.clamp(img_tensor, 0, 1)
        
        # 计算百分位数
        img_np = img_temp.cpu().numpy().flatten()
        lower_val = np.percentile(img_np, lower_percentile)
        upper_val = np.percentile(img_np, upper_percentile)
        
        if upper_val > lower_val:
            # 使用百分位数归一化
            img_normalized = (img_temp - lower_val) / (upper_val - lower_val + 1e-8)
            img_normalized = torch.clamp(img_normalized, 0, 1)
        else:
            img_normalized = img_temp
        
        return img_normalized
    
    # 对生成图像和真实图像都使用相同的百分位数归一化
    result_rgb_clamped = percentile_normalize(gen_img_tensor)
    real_rgb_clamped = percentile_normalize(real_img_tensor)
    
    # 转换为numpy数组用于保存
    result_np = result_rgb_clamped.cpu().float().numpy()
    real_np = real_rgb_clamped.cpu().float().numpy()
    
    # 转换维度 (B, C, H, W) -> (B, H, W, C)
    result_np = np.transpose(result_np, (0, 2, 3, 1))
    real_np = np.transpose(real_np, (0, 2, 3, 1))
    
    # 保存生成的图片
    result_img = result_np[0]
    result_img = np.clip(result_img, 0, 1)
    result_img = (result_img * 255).astype(np.uint8)
    result_pil = Image.fromarray(result_img)
    result_path = os.path.join(save_dir, f'sample_{sample_idx+1}_generated.png')
    result_pil.save(result_path)
    print(f"Saved generated image: {result_path}")
    
    # 保存真实图片
    real_img = real_np[0]
    real_img = np.clip(real_img, 0, 1)
    real_img = (real_img * 255).astype(np.uint8)
    real_pil = Image.fromarray(real_img)
    real_path = os.path.join(save_dir, f'sample_{sample_idx+1}_ground_truth.png')
    real_pil.save(real_path)
    print(f"Saved ground truth image: {real_path}")
    
    # 保存对比图（并排显示）
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(result_img)
    if psnr_value is not None and ssim_value is not None:
        axes[0].set_title(f'Generated Image (PSNR: {psnr_value:.4f} dB, SSIM: {ssim_value:.4f})')
    else:
        axes[0].set_title(f'Generated Image (Epoch {epoch}, Sample {sample_idx+1})')
    axes[0].axis('off')
    axes[1].imshow(real_img)
    axes[1].set_title('Ground Truth')
    axes[1].axis('off')
    plt.tight_layout()
    comparison_path = os.path.join(save_dir, f'sample_{sample_idx+1}_comparison.png')
    plt.savefig(comparison_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved comparison image: {comparison_path}")

def load_pkl_data(pkl_path, num_samples=3):
    """加载pkl文件的前num_samples个样本"""
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    samples = []
    for i in range(min(num_samples, len(data))):
        sample = {
            'ground_truth': data[i].ground_truth,
            'simulate_image0': data[i].simulate_image0,
            'simulate_image1': data[i].simulate_image1,
            'simulate_image2': data[i].simulate_image2,
            'simulate_image3': data[i].simulate_image3,
            'simulate_image4': data[i].simulate_image4,
            'simulate_image5': data[i].simulate_image5,
            'simulate_image6': data[i].simulate_image6,
            'simulate_image7': data[i].simulate_image7,
            'wavelengths': data[i].wavelengths,
            'apertures': data[i].apertures
        }
        samples.append(sample)
    
    return samples

def preprocess_image(image_array):
    """将numpy数组转换为tensor"""
    PIL_image = Image.fromarray(np.uint8(image_array * 255))
    transform = transforms.Compose([transforms.ToTensor()])
    return transform(PIL_image)

def find_all_models(checkpoints_dir):
    """查找所有保存的模型（支持CycleGAN格式和普通GAN格式）"""
    model_files = []
    if not os.path.exists(checkpoints_dir):
        print(f"警告: 检查点目录不存在: {checkpoints_dir}")
        return model_files
    
    # 收集所有epoch编号
    epochs = set()
    
    # 查找CycleGAN格式的模型文件: {epoch}_net_G_A2B.pth, {epoch}_net_G_B2A.pth, {epoch}_net_D_A.pth, {epoch}_net_D_B.pth
    for filename in os.listdir(checkpoints_dir):
        # CycleGAN格式
        match_cyclegan = re.match(r'(\d+)_net_G_A2B\.pth', filename)
        if match_cyclegan:
            epoch = int(match_cyclegan.group(1))
            epochs.add(epoch)
    
    # 如果没有找到CycleGAN格式，尝试查找普通GAN格式: {epoch}_net_generator.pth
    if not epochs:
        for filename in os.listdir(checkpoints_dir):
            match_gan = re.match(r'(\d+)_net_generator\.pth', filename)
            if match_gan:
                epoch = int(match_gan.group(1))
                epochs.add(epoch)
    
    # 为每个epoch创建模型文件信息
    for epoch in sorted(epochs):
        # 检查CycleGAN格式
        g_a2b_path = os.path.join(checkpoints_dir, f'{epoch}_net_G_A2B.pth')
        g_b2a_path = os.path.join(checkpoints_dir, f'{epoch}_net_G_B2A.pth')
        d_a_path = os.path.join(checkpoints_dir, f'{epoch}_net_D_A.pth')
        d_b_path = os.path.join(checkpoints_dir, f'{epoch}_net_D_B.pth')
        
        if os.path.exists(g_a2b_path) and os.path.exists(g_b2a_path):
            # CycleGAN模型
            model_files.append({
                'epoch': epoch,
                'model_type': 'cyclegan',
                'generator_a2b_path': g_a2b_path,
                'generator_b2a_path': g_b2a_path,
                'discriminator_a_path': d_a_path if os.path.exists(d_a_path) else None,
                'discriminator_b_path': d_b_path if os.path.exists(d_b_path) else None
            })
        else:
            # 检查普通GAN格式
            generator_path = os.path.join(checkpoints_dir, f'{epoch}_net_generator.pth')
            discriminator_path = os.path.join(checkpoints_dir, f'{epoch}_net_discriminator.pth')
            
            if os.path.exists(generator_path):
                model_files.append({
                    'epoch': epoch,
                    'model_type': 'gan',
                    'generator_path': generator_path,
                    'discriminator_path': discriminator_path if os.path.exists(discriminator_path) else None
                })
    
    # 按epoch排序
    model_files.sort(key=lambda x: x['epoch'])
    return model_files


def generate_comparison_table(results, output_file):
    """生成比较表格并保存到txt文件"""
    if not results:
        print("没有测试结果，无法生成比较表格")
        return
    
    # 按epoch排序
    results.sort(key=lambda x: x['epoch'])
    
    # 生成表格
    lines = []
    lines.append("=" * 100)
    lines.append("所有模型测试结果比较表")
    lines.append("=" * 100)
    lines.append("")
    lines.append(f"{'Epoch':<10} {'MSE':<15} {'SSIM':<15} {'PSNR (dB)':<15} {'测试样本数':<15}")
    lines.append("-" * 100)
    
    for result in results:
        lines.append(f"{result['epoch']:<10} {result['mse']:<15.6f} {result['ssim']:<15.6f} {result['psnr']:<15.4f} {result['test_count']:<15}")
    
    lines.append("")
    lines.append("=" * 100)
    lines.append("指标说明:")
    lines.append("  - MSE (Mean Squared Error): 均方误差，越小越好")
    lines.append("  - SSIM (Structural Similarity Index): 结构相似性指数，范围[0,1]，越大越好")
    lines.append("  - PSNR (Peak Signal-to-Noise Ratio): 峰值信噪比，单位dB，越大越好")
    lines.append("")
    lines.append("=" * 100)
    lines.append("最佳模型:")
    
    # 找出最佳模型（根据SSIM和PSNR，MSE越小越好）
    best_mse = min(results, key=lambda x: x['mse'])
    best_ssim = max(results, key=lambda x: x['ssim'])
    best_psnr = max(results, key=lambda x: x['psnr'])
    
    lines.append(f"  最低MSE: Epoch {best_mse['epoch']} (MSE={best_mse['mse']:.6f})")
    lines.append(f"  最高SSIM: Epoch {best_ssim['epoch']} (SSIM={best_ssim['ssim']:.6f})")
    lines.append(f"  最高PSNR: Epoch {best_psnr['epoch']} (PSNR={best_psnr['psnr']:.4f}dB)")
    lines.append("")
    
    # 综合评分
    mse_values = [r['mse'] for r in results]
    mse_min, mse_max = min(mse_values), max(mse_values)
    mse_range = mse_max - mse_min if mse_max > mse_min else 1.0
    
    for result in results:
        mse_norm = (result['mse'] - mse_min) / mse_range
        score = 0.4 * result['ssim'] + 0.4 * (result['psnr'] / 50.0) + 0.2 * (1 - mse_norm)
        result['score'] = score
    
    best_overall = max(results, key=lambda x: x['score'])
    lines.append(f"  综合最佳: Epoch {best_overall['epoch']} (综合评分={best_overall['score']:.4f})")
    lines.append(f"    - MSE: {best_overall['mse']:.6f}")
    lines.append(f"    - SSIM: {best_overall['ssim']:.6f}")
    lines.append(f"    - PSNR: {best_overall['psnr']:.4f}dB")
    lines.append("")
    lines.append("=" * 100)
    
    # 写入文件
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    
    print(f"\n比较表格已保存到: {output_file}")


def test_single_model(model, opt, test_data, epoch, output_dir, num_samples=3):
    """测试单个模型（保留原有的图片保存代码，按轮数保存生成的图像）"""
    model.eval()
    
    # 存储所有指标
    all_psnr = []
    all_ssim = []
    all_mse = []
    
    # 创建该epoch的输出目录（按轮数组织）
    epoch_output_dir = os.path.join(output_dir, f'epoch_{epoch}')
    os.makedirs(epoch_output_dir, exist_ok=True)
    print(f"\n[Epoch {epoch}] 图片将保存到: {epoch_output_dir}")
    
    # 使用参数指定的样本数量
    num_test_samples = min(num_samples, len(test_data))
    
    with torch.no_grad():
        for idx in range(num_test_samples):
            data_item = test_data[idx]
            print(f"\n[Epoch {epoch}] 处理样本 {idx + 1}/{num_test_samples}")
            
            # 准备输入数据 - 使用新的数据结构（input和output都是3通道）
            input_img = data_item.input  # 快速染色图像 (H, W, 3)
            output_img = data_item.output  # 石蜡染色图像 (H, W, 3)
            
            # 转换为tensor并调整维度 (H, W, 3) -> (1, 3, H, W)
            if len(input_img.shape) == 3 and input_img.shape[2] == 3:
                real_A = torch.from_numpy(input_img).permute(2, 0, 1).unsqueeze(0).float()
            else:
                real_A = torch.from_numpy(input_img).unsqueeze(0).float()
            
            if len(output_img.shape) == 3 and output_img.shape[2] == 3:
                real_B = torch.from_numpy(output_img).permute(2, 0, 1).unsqueeze(0).float()
            else:
                real_B = torch.from_numpy(output_img).unsqueeze(0).float()
            
            # 归一化到[-1, 1]范围（CycleGAN标准）
            real_A = (real_A - 0.5) / 0.5
            real_B = (real_B - 0.5) / 0.5
            
            # 转换到GPU
            if opt.gpu_ids:
                real_A = real_A.cuda()
                real_B = real_B.cuda()
            
            # 前向传播 - CycleGAN使用set_input(real_A, real_B)
            model.set_input(real_A, real_B)
            model.test()
            
            # 保存原始的real_A和real_B用于保存图片
            real_A_original = real_A  # 保存原始的real_A
            real_B_original = real_B  # 保存原始的real_B
            
            # 判断模型类型并适配属性名称
            is_cyclegan = hasattr(model, 'fake_B') and hasattr(model, 'real_B')
            
            if is_cyclegan:
                # CycleGAN模型：使用fake_B作为生成的HE图，real_B作为输入的HE图
                # test()已经调用了forward()，所以重建图像已经计算好了
                result_rgb = model.fake_B  # 生成的HE图
                real_rgb_for_metrics = model.real_B  # 输入的HE图
            else:
                # 普通GAN模型：使用result_rgb和real_rgb
                result_rgb = model.result_rgb
                real_rgb_for_metrics = model.real_rgb
            
            # 计算指标
            # 确保real_rgb和result_rgb的形状一致
            if real_rgb_for_metrics.shape != result_rgb.shape:
                # 如果尺寸不一致，调整real_rgb的尺寸
                real_rgb_for_metrics = torch.nn.functional.interpolate(real_rgb_for_metrics, size=result_rgb.shape[2:], mode='bilinear', align_corners=False)
            
            # 为指标计算：将图像归一化到[0, 1]范围（GAN输出在[-1, 1]，需要转换）
            # 先clamp到[-1, 1]范围
            result_rgb_for_metrics = torch.clamp(result_rgb, -1, 1)
            real_rgb_for_metrics = torch.clamp(real_rgb_for_metrics, -1, 1)
            
            # 从[-1, 1]转换到[0, 1]（与test_samples.py保持一致，用于指标计算）
            result_rgb_for_metrics = (result_rgb_for_metrics + 1) / 2
            real_rgb_for_metrics = (real_rgb_for_metrics + 1) / 2
            
            # 再次clamp确保在[0, 1]范围
            result_rgb_for_metrics = torch.clamp(result_rgb_for_metrics, 0, 1)
            real_rgb_for_metrics = torch.clamp(real_rgb_for_metrics, 0, 1)
            
            # 计算MSE（使用转换后的图像）
            mse = torch.mean((result_rgb_for_metrics - real_rgb_for_metrics) ** 2).item()
            all_mse.append(mse)
            
            # 计算PSNR和SSIM（使用转换后的图像）
            psnr_value = PSNR(result_rgb_for_metrics, real_rgb_for_metrics, data_range=1.0)
            ssim_value = SSIM(result_rgb_for_metrics, real_rgb_for_metrics, data_range=1.0)
            
            all_psnr.append(psnr_value.item())
            all_ssim.append(ssim_value.item())
            
            print(f"[Epoch {epoch}] 样本 {idx + 1} - PSNR: {psnr_value.item():.4f} dB, SSIM: {ssim_value.item():.4f}")
            
            # real_rgb_original 已经在前面定义了，这里不需要重新定义
            
            # 使用模块化的图片保存函数（确保颜色一致，不修改此函数）
            # 图片将保存到 epoch_output_dir 目录，按轮数组织
            save_images(
                gen_img_tensor=result_rgb,  # 原始的 [-1, 1] 范围
                real_img_tensor=real_B_original,  # 原始的 [-1, 1] 范围，与生成图像一致
                save_dir=epoch_output_dir,
                epoch=epoch,
                sample_idx=idx,
                psnr_value=psnr_value.item(),
                ssim_value=ssim_value.item()
            )
            
            # 保存输入的快速染色图像（real_A）
            save_input_image(
                input_img_tensor=real_A_original,  # 输入的快速染色图像
                save_dir=epoch_output_dir,
                epoch=epoch,
                sample_idx=idx
            )
            
            # 保存CycleGAN完整循环对比图
            # 注意：应该使用原始的 [-1, 1] 范围的 tensor
            save_cyclegan_comparison(
                model=model,
                real_A_input=real_A_original,  # 使用原始的real_A (快速染色图像)
                real_B_input=real_B_original,  # 使用原始的real_B (石蜡染色图像)
                save_dir=epoch_output_dir,
                epoch=epoch,
                sample_idx=idx
            )
    
    # 计算平均指标
    if len(all_psnr) > 0:
        avg_psnr = np.mean(all_psnr)
        avg_ssim = np.mean(all_ssim)
        avg_mse = np.mean(all_mse)
        
        print(f"\n[Epoch {epoch}] 测试完成，平均指标:")
        print(f"  - MSE: {avg_mse:.6f}")
        print(f"  - SSIM: {avg_ssim:.6f}")
        print(f"  - PSNR: {avg_psnr:.4f} dB")
        print(f"  - 图片已保存到: {epoch_output_dir}")
        
        return {
            'epoch': epoch,
            'mse': avg_mse,
            'ssim': avg_ssim,
            'psnr': avg_psnr,
            'test_count': len(all_psnr)
        }
    else:
        return None


def test_samples():
    """主函数：测试所有保存的模型（仅测试100 epoch之后的模型）"""
    import argparse
    
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='测试CycleGAN模型（仅测试100 epoch之后）')
    parser.add_argument('--checkpoints_dir', type=str, default='./checkpoints/',
                       help='检查点目录')
    parser.add_argument('--name', type=str, default='in',
                       help='实验名称（检查点子目录）')
    parser.add_argument('--test_data_path', type=str, 
                       default='/home/data4/FSA/cyclegan8/data_input/train_pkldata',
                       help='测试数据路径（pkl文件所在目录）')
    parser.add_argument('--results_dir', type=str, default='./test_results(快速染色)',
                       help='结果保存目录')
    parser.add_argument('--gpu_ids', type=str, default='0',
                       help='使用的GPU ID')
    parser.add_argument('--num_samples', type=int, default=5,
                       help='测试多少个样本')
    parser.add_argument('--min_epoch', type=int, default=0,
                       help='最小epoch（只测试此epoch之后的模型）')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("开始测试所有保存的模型（仅测试100 epoch之后的模型）")
    print("=" * 60)
    
    # 设置GPU（如果命令行指定了，使用命令行参数；否则使用配置文件）
    if args.gpu_ids and args.gpu_ids != '0':  # 如果命令行指定了非默认值，使用命令行参数
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_ids
    # 否则使用配置文件中的设置（已经在导入gpu_config时设置）
    
    # 解析参数
    opt = TrainOptions().parse()
    str_ids = args.gpu_ids.split(',')
    opt.gpu_ids = []
    for str_id in str_ids:
        id = int(str_id)
        if id >= 0:
            opt.gpu_ids.append(id)
    opt.isTrain = False  # 设置为测试模式
    opt.checkpoints_dir = args.checkpoints_dir
    opt.name = args.name
    opt.continue_train = True  # 需要加载模型
    
    if len(opt.gpu_ids) > 0:
        torch.cuda.set_device(opt.gpu_ids[0])
    
    # 定义路径
    BASE_DIR = '/home/data4/FSA/cyclegan8'
    DATA_INPUT_DIR = args.test_data_path
    CHECKPOINTS_DIR = os.path.join(args.checkpoints_dir, args.name)
    TEST_OUTPUT_DIR = args.results_dir
    
    # 创建输出目录
    os.makedirs(TEST_OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.join(TEST_OUTPUT_DIR, 'images'), exist_ok=True)
    os.makedirs(os.path.join(TEST_OUTPUT_DIR, 'metrics'), exist_ok=True)
    
    # 查找所有模型（确保所有轮数的模型都被找到）
    print(f"\n扫描模型目录: {CHECKPOINTS_DIR}")
    all_model_files = find_all_models(CHECKPOINTS_DIR)
    
    if not all_model_files:
        print(f"错误: 在 {CHECKPOINTS_DIR} 中未找到任何模型文件")
        print("支持的模型文件格式:")
        print("  - CycleGAN格式: {epoch}_net_G_A2B.pth, {epoch}_net_G_B2A.pth, {epoch}_net_D_A.pth, {epoch}_net_D_B.pth")
        return
    
    # 过滤出100 epoch之后的模型
    model_files = [mf for mf in all_model_files if mf['epoch'] >= args.min_epoch]
    
    if not model_files:
        print(f"错误: 未找到 {args.min_epoch} epoch 之后的模型")
        print(f"找到的所有epoch: {sorted([mf['epoch'] for mf in all_model_files])}")
        return
    
    print(f"\n找到 {len(all_model_files)} 个模型，将测试 {len(model_files)} 个模型（epoch >= {args.min_epoch}）:")
    for mf in model_files:
        if mf.get('model_type') == 'cyclegan':
            print(f"  - Epoch {mf['epoch']}: CycleGAN模型")
            print(f"    ├── {os.path.basename(mf['generator_a2b_path'])}")
            print(f"    ├── {os.path.basename(mf['generator_b2a_path'])}")
    images_dir = os.path.join(TEST_OUTPUT_DIR, 'images')
    print(f"\n所有模型的生成图像将按轮数保存到: {images_dir}")
    print(f"  目录结构: images/epoch_<轮数>/sample_<样本编号>_*.png")
    
    # 加载测试数据
    test_pkl_path = os.path.join(DATA_INPUT_DIR, 'train_pkldata1.pkl')
    if not os.path.exists(test_pkl_path):
        # 尝试另一个路径
        test_pkl_path = os.path.join(DATA_INPUT_DIR, 'train_pkldata', 'train_pkldata45.pkl')
        if not os.path.exists(test_pkl_path):
            print(f"错误: 测试数据文件不存在: {test_pkl_path}")
            return
    
    print(f"\n加载测试数据: {test_pkl_path}")
    with open(test_pkl_path, 'rb') as f:
        test_data = pickle.load(f)
    num_test_samples = min(args.num_samples, len(test_data))
    print(f"测试数据包含 {len(test_data)} 个样本，将使用前 {num_test_samples} 个样本进行测试")
    
    # 测试所有模型（确保所有轮数的模型都被测试）
    results = []
    
    print(f"\n{'='*60}")
    print(f"开始测试所有 {len(model_files)} 个模型（按轮数顺序）")
    print(f"{'='*60}\n")
    
    for model_info in tqdm(model_files, desc='测试所有轮数的模型', unit='epoch'):
        epoch = model_info['epoch']
        print(f"\n{'='*60}")
        print(f"正在测试 Epoch {epoch} 模型 ({model_files.index(model_info) + 1}/{len(model_files)})")
        print(f"{'='*60}")
        
        try:
            # 根据模型类型创建模型
            opt.which_epoch = str(epoch)
            opt.continue_train = True
            
            # 只使用CycleGAN模型
            model = CycleGAN(opt)
            model.eval()
            
            # 测试模型（图片将按轮数保存到对应的epoch目录）
            result = test_single_model(model, opt, test_data, epoch, 
                                     images_dir,
                                     num_samples=args.num_samples)
            
            if result:
                results.append(result)
                
                # 保存该模型的指标
                metrics_file = os.path.join(TEST_OUTPUT_DIR, 'metrics', f'epoch_{epoch}_metrics.txt')
                with open(metrics_file, 'w', encoding='utf-8') as f:
                    f.write(f'Epoch {epoch} 测试结果:\n')
                    f.write(f'  测试样本数: {result["test_count"]}\n')
                    f.write(f'  MSE: {result["mse"]:.6f}\n')
                    f.write(f'  SSIM: {result["ssim"]:.6f}\n')
                    f.write(f'  PSNR: {result["psnr"]:.4f} dB\n')
                
                print(f"\n[Epoch {epoch}] 测试完成:")
                print(f"  - MSE: {result['mse']:.6f}")
                print(f"  - SSIM: {result['ssim']:.6f}")
                print(f"  - PSNR: {result['psnr']:.4f} dB")
                print(f"  - 指标已保存到: {metrics_file}")
                print(f"  - 图片已保存到: {os.path.join(images_dir, f'epoch_{epoch}')}")
            else:
                print(f"\n[Epoch {epoch}] 警告: 测试未产生结果")
            
            # 清理GPU内存
            del model
            torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"\n[Epoch {epoch}] 错误: 测试模型时出错: {str(e)}")
            import traceback
            traceback.print_exc()
            continue
    
    # 生成比较表格
    if results:
        print(f"\n{'='*60}")
        print("生成比较表格")
        print(f"{'='*60}")
        comparison_file = os.path.join(TEST_OUTPUT_DIR, 'model_comparison.txt')
        generate_comparison_table(results, comparison_file)
        
        print(f"\n{'='*60}")
        print("测试完成！所有轮数的模型已测试完毕")
        print(f"{'='*60}")
        print(f"\n所有结果保存在: {TEST_OUTPUT_DIR}")
        print(f"\n📁 图片目录结构（按轮数组织）:")
        print(f"  {images_dir}/")
        for result in sorted(results, key=lambda x: x['epoch']):
            epoch_dir = os.path.join(images_dir, f'epoch_{result["epoch"]}')
            epoch_num = result['epoch']
            print(f"    ├── epoch_{epoch_num}/  (Epoch {epoch_num} 的生成图像)")
            print(f"    │   ├── sample_1_input.png          (输入的快速染色图像)")
            print(f"    │   ├── sample_1_generated.png       (生成的石蜡染色图像)")
            print(f"    │   ├── sample_1_ground_truth.png    (真实的石蜡染色图像)")
            print(f"    │   ├── sample_1_comparison.png      (生成图与真实图对比)")
            print(f"    │   ├── sample_1_cyclegan_comparison.png  (CycleGAN完整循环对比)")
            print(f"    │   └── ... (其他样本)")
        print(f"\n📊 指标文件:")
        print(f"  {os.path.join(TEST_OUTPUT_DIR, 'metrics')}/")
        print(f"    └── epoch_<轮数>_metrics.txt  (每个轮数的详细指标)")
        print(f"\n📋 比较表格:")
        print(f"  {comparison_file}")
        print(f"\n✅ 已成功测试 {len(results)} 个模型，所有轮数的生成图像已按轮数保存")
    else:
        print("\n❌ 错误: 没有成功测试任何模型")

if __name__ == '__main__':
    test_samples()

