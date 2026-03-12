import numpy as np
import torch
import os
import gc

# 统一GPU配置 - 从配置文件读取
import gpu_config  # 这会自动设置 CUDA_VISIBLE_DEVICES
from collections import OrderedDict
from torch.autograd import Variable
from cyclegan_model import CycleGAN
import scipy.io
import torch.nn as nn
import time
from PIL import Image
from options.train_options import TrainOptions
from predata.data_generator_all import DataGenerator
from predata.datasets_processing import TrainingData
import torch.utils.data as Data
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt
from tqdm import tqdm
import pickle
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from test4 import save_images, save_cyclegan_comparison
from util.metrics import PSNR, SSIM

# 项目根路径（将在 train() 函数中从 opt.project_root 读取）


def clear_memory():
    """清理内存和GPU缓存"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def calculate_metrics(gen_img, real_img):
    """计算MSE, SSIM, PSNR"""
    if gen_img.shape != real_img.shape:
        raise ValueError(f"生成图像和真实图像的形状不一致: {gen_img.shape} vs {real_img.shape}")

    gen_img = (gen_img + 1) / 2
    real_img = (real_img + 1) / 2

    gen_np = gen_img.squeeze().cpu().numpy().transpose(1, 2, 0)
    real_np = real_img.squeeze().cpu().numpy().transpose(1, 2, 0)

    if gen_np.shape[-1] == 3:
        gen_gray = np.mean(gen_np, axis=2)
        real_gray = np.mean(real_np, axis=2)
    else:
        gen_gray = gen_np.squeeze()
        real_gray = real_np.squeeze()

    mse = np.mean((gen_np - real_np) ** 2)
    ssim_value = ssim(gen_gray, real_gray, data_range=1.0)
    psnr_value = psnr(real_np, gen_np, data_range=1.0)

    return mse, ssim_value, psnr_value


def tensor_to_image(tensor):
    """将tensor转换为numpy图像数组"""
    if len(tensor.shape) == 4:
        tensor = tensor.squeeze(0)
    img = tensor.cpu().numpy()
    if img.shape[0] == 3 or img.shape[0] == 8:  # CHW格式
        img = img.transpose(1, 2, 0)
    # 归一化到[0, 255]
    img = (img + 1) / 2 * 255
    img = np.clip(img, 0, 255).astype(np.uint8)
    # 如果是8通道，只显示第一个通道作为灰度图
    if img.shape[2] == 8:
        img = img[:, :, 0:1]  # 取第一个通道
        img = np.repeat(img, 3, axis=2)  # 转换为3通道用于显示
    return img

def test_model(model, test_data_path, epoch, opt):
    """测试模型，使用train_pkldata80.pkl的前5个样本，使用test4方式保存和对比图像"""
    model.eval()
    test_results_dir = os.path.join(opt.checkpoints_dir, opt.name, 'test_results', f'epoch_{epoch}')
    os.makedirs(test_results_dir, exist_ok=True)
    
    # 加载测试数据 - 使用train_pkldata80.pkl
    test_file = os.path.join(opt.project_root, 'data_input', 'train_pkldata', 'train_pkldata0.pkl')
    if not os.path.exists(test_file):
        print(f"测试文件不存在: {test_file}")
        return
    
    with open(test_file, 'rb') as f:
        test_data = pickle.load(f)
    
    # 只使用前5个样本
    test_samples = test_data[:5]
    
    total_mse = 0.0
    total_ssim = 0.0
    total_psnr = 0.0
    
    with torch.no_grad():
        for idx, data_item in enumerate(test_samples):
            # 准备输入数据 - 现在使用input和output（都是3通道）
            input_img = data_item.input  # (H, W, 3)
            output_img = data_item.output  # (H, W, 3)
            
            # 转换为tensor并调整维度 (H, W, 3) -> (1, 3, H, W)
            if len(input_img.shape) == 3 and input_img.shape[2] == 3:
                real_A = torch.from_numpy(input_img).permute(2, 0, 1).unsqueeze(0).float()
            else:
                real_A = torch.from_numpy(input_img).unsqueeze(0).float()
            
            if len(output_img.shape) == 3 and output_img.shape[2] == 3:
                real_B = torch.from_numpy(output_img).permute(2, 0, 1).unsqueeze(0).float()
            else:
                real_B = torch.from_numpy(output_img).unsqueeze(0).float()
            
            # 转换到GPU
            if opt.gpu_ids:
                real_A = real_A.cuda()
                real_B = real_B.cuda()
            
            # 设置输入并前向传播
            model.set_input(real_A, real_B)
            model.test()
            
            # 获取生成的HE图像和真实HE图像
            fake_he = model.fake_B  # G_A2B生成：多光谱->HE
            real_he = model.real_B  # 3通道HE染色
            
            # 计算指标（使用fake_he和real_he）
            # 确保形状一致
            if real_he.shape != fake_he.shape:
                real_he = torch.nn.functional.interpolate(real_he, size=fake_he.shape[2:], mode='bilinear', align_corners=False)
            
            # 为指标计算：将图像归一化到[0, 1]范围
            result_rgb_for_metrics = torch.clamp(fake_he, -1, 1)
            real_rgb_for_metrics = torch.clamp(real_he, -1, 1)
            
            # 从[-1, 1]转换到[0, 1]
            result_rgb_for_metrics = (result_rgb_for_metrics + 1) / 2
            real_rgb_for_metrics = (real_rgb_for_metrics + 1) / 2
            
            # 再次clamp确保在[0, 1]范围
            result_rgb_for_metrics = torch.clamp(result_rgb_for_metrics, 0, 1)
            real_rgb_for_metrics = torch.clamp(real_rgb_for_metrics, 0, 1)
            
            # 计算MSE
            mse = torch.mean((result_rgb_for_metrics - real_rgb_for_metrics) ** 2).item()
            total_mse += mse
            
            # 计算PSNR和SSIM
            psnr_value = PSNR(result_rgb_for_metrics, real_rgb_for_metrics, data_range=1.0)
            ssim_value = SSIM(result_rgb_for_metrics, real_rgb_for_metrics, data_range=1.0)
            
            total_ssim += ssim_value.item()
            total_psnr += psnr_value.item()
            
            # 使用test4的保存方式（使用百分位数归一化，使图像更亮）
            save_images(
                gen_img_tensor=fake_he,  # 原始的 [-1, 1] 范围
                real_img_tensor=real_he,  # 原始的 [-1, 1] 范围
                save_dir=test_results_dir,
                epoch=epoch,
                sample_idx=idx,
                psnr_value=psnr_value.item(),
                ssim_value=ssim_value.item()
            )
            
            # 保存CycleGAN完整循环对比图
            save_cyclegan_comparison(
                model=model,
                real_A_input=real_A,  # 使用input作为第一个输入（快速染色图）
                real_B_input=real_B,  # 使用output作为第二个输入（石蜡染色图）
                save_dir=test_results_dir,
                epoch=epoch,
                sample_idx=idx
            )
            
            # 清理tensor变量
            del real_A, real_B
            del fake_he, real_he, result_rgb_for_metrics, real_rgb_for_metrics
            
            # 每个样本测试后清理内存
            clear_memory()
            
            print(f'  Sample {idx+1}/{len(test_samples)} - MSE: {mse:.4f}, SSIM: {ssim_value.item():.4f}, PSNR: {psnr_value.item():.4f}')
    
    # 计算平均指标
    avg_mse = total_mse / len(test_samples)
    avg_ssim = total_ssim / len(test_samples)
    avg_psnr = total_psnr / len(test_samples)
    
    # 保存指标
    with open(os.path.join(test_results_dir, 'metrics.txt'), 'w') as f:
        f.write(f'Epoch: {epoch}\n')
        f.write(f'Average MSE: {avg_mse:.4f}\n')
        f.write(f'Average SSIM: {avg_ssim:.4f}\n')
        f.write(f'Average PSNR: {avg_psnr:.4f}\n')
    
    print(f'  Average Metrics - MSE: {avg_mse:.4f}, SSIM: {avg_ssim:.4f}, PSNR: {avg_psnr:.4f}')
    
    # 清理测试数据
    del test_data, test_samples
    clear_memory()
    
    model.train()


def train():
    # 统一GPU配置 - 从配置文件读取
    physical_gpu_id = int(gpu_config.PHYSICAL_GPU_ID)  # 物理GPU索引
    print('=' * 60)
    print('GPU配置验证')
    print('=' * 60)
    if torch.cuda.is_available():
        visible_gpu_count = torch.cuda.device_count()
        if visible_gpu_count > 0:
            current_device = torch.cuda.current_device()
            gpu_name = torch.cuda.get_device_name(current_device)
            gpu_memory = torch.cuda.get_device_properties(current_device).total_memory / 1024**3  # GB
            print(f'✓ 使用GPU: 物理索引{physical_gpu_id}')
            print(f'  GPU名称: {gpu_name}')
            print(f'  显存大小: {gpu_memory:.2f} GB')
            print(f'  PyTorch可见GPU索引: {current_device}')
            if 'A40' not in gpu_name and 'A40' not in gpu_name.upper():
                print(f'  ⚠️  警告: 当前GPU不是A40，而是 {gpu_name}')
            else:
                print(f'  ✓ 确认: 正在使用A40 GPU')
        else:
            print('  ⚠️  警告: 未检测到可用GPU')
            return
    else:
        print('  ⚠️  错误: CUDA不可用，无法使用GPU训练')
        return
    print('=' * 60)
    
    opt = TrainOptions().parse()
    
    # 创建TensorBoard日志记录器
    log_dir = os.path.join(opt.project_root, "data_output", "cyclegan_logs")
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)
    # 统一GPU配置 - 从配置文件读取
    opt.gpu_ids = [gpu_config.PYTORCH_GPU_ID]
    opt.batchSize = 1  # 批次大小固定为1
    opt.niter = 500  # 训练500轮次
    # 损失权重和GAN类型已在 train_options.py 中设置默认值，无需在此处硬编码
    print(f'使用GAN类型: {opt.gan_type}')
    print(f'学习率: {opt.lr}')
    print(f'GAN损失权重: gan_weight={opt.gan_weight}')
    print(f'循环一致性损失权重: lambda_A={opt.lambda_A}, lambda_B={opt.lambda_B}')
    print(f'身份损失权重: identity={opt.identity}')
    print(f'感知损失权重: perceptual_weight={opt.perceptual_weight}')
    
    # 自动查找最新的检查点并继续训练
    start_epoch = 1
    opt.continue_train = True  # 强制继续训练
    if opt.which_epoch == 'latest':
        # 查找最新的模型文件
        checkpoint_dir = os.path.join(opt.checkpoints_dir, opt.name)
        if os.path.exists(checkpoint_dir):
            model_files = [f for f in os.listdir(checkpoint_dir) if f.endswith('_net_G_A2B.pth')]
            if model_files:
                # 提取epoch号
                epoch_numbers = []
                for f in model_files:
                    try:
                        epoch_num = int(f.split('_')[0])
                        epoch_numbers.append(epoch_num)
                    except:
                        pass
                if epoch_numbers:
                    start_epoch = max(epoch_numbers) + 1
                    opt.which_epoch = str(max(epoch_numbers))
                    print(f'继续训练：从epoch {start_epoch}开始（加载epoch {opt.which_epoch}的模型）')
        else:
            print('未找到检查点目录，从头开始训练')
            opt.continue_train = False
            opt.which_epoch = 'latest'
    else:
        # 从指定的epoch继续
        try:
            start_epoch = int(opt.which_epoch) + 1
            print(f'继续训练：从epoch {start_epoch}开始（加载epoch {opt.which_epoch}的模型）')
        except:
            print(f'无法解析which_epoch={opt.which_epoch}，从epoch 1开始训练')
            start_epoch = 1
            opt.which_epoch = 'latest'
    
    total_steps = 0
    model = CycleGAN(opt)
    model.train()
    
    # 训练500轮次
    num_epochs = 500
    test_data_path = os.path.join(opt.project_root, 'data_input', 'train_pkldata')
    
    for epoch in tqdm(range(start_epoch, num_epochs + 1), desc='Training Progress'):
        epoch_start_time = time.time()
        epoch_losses = {
            'G_A2B': 0.0,
            'G_B2A': 0.0,
            'D_A': 0.0,
            'D_B': 0.0
        }
        batch_count = 0
        
        for item in opt.train_cross_items:
            train_data_loader = DataGenerator(opt, [item], True, False)
            batch_nums = train_data_loader.data_nums
            
            for j in tqdm(range(batch_nums), desc=f'Epoch {epoch} - Item {item}', leave=False):
                # 清理之前的数据加载器（如果存在）
                if j == 0 and item != opt.train_cross_items[0]:
                    clear_memory()
                output_batch, input_batch = train_data_loader.forward(opt)
                
                # 处理批次数据 - 现在input_batch和output_batch都是3通道图像列表
                real_A = torch.stack(input_batch, 0)  # (B, 3, H, W)
                real_B = torch.stack(output_batch, 0)  # (B, 3, H, W)
                
                total_steps += opt.batchSize
                batch_count += 1
                
                # 设置输入并优化
                model.set_input(real_A, real_B)
                model.optimize_parameters()
                
                # 获取损失
                errors = model.get_current_errors()
                
                # 累加损失（只累加需要记录的4个损失）
                for key in epoch_losses:
                    if key in errors:
                        epoch_losses[key] += errors[key]
                
                # 记录到TensorBoard（只记录两个生成器和两个判别器的损失）
                writer.add_scalar('Loss/G_A2B', errors['G_A2B'], total_steps)
                writer.add_scalar('Loss/G_B2A', errors['G_B2A'], total_steps)
                writer.add_scalar('Loss/D_A', errors['D_A'], total_steps)
                writer.add_scalar('Loss/D_B', errors['D_B'], total_steps)
                
                # 清理不需要的变量
                del real_A, real_B
                del input_batch, output_batch
                
                # 每10个batch清理一次GPU缓存
                if (j + 1) % 10 == 0:
                    clear_memory()
                    print(f'\nEpoch {epoch}, Batch {j+1}/{batch_nums}:')
                    print(f'  G_A2B: {errors["G_A2B"]:.4f}, G_B2A: {errors["G_B2A"]:.4f}, '
                          f'D_A: {errors["D_A"]:.4f}, D_B: {errors["D_B"]:.4f}')
                
                # 清理errors字典（避免内存累积）
                del errors
        
        # 计算平均损失
        for key in epoch_losses:
            epoch_losses[key] /= batch_count
            # 只记录两个生成器和两个判别器的epoch级损失
            writer.add_scalar(f'Loss_Epoch/{key}', epoch_losses[key], epoch)
        
        # 清理数据加载器
        del train_data_loader
        clear_memory()
        
        # 更新当前epoch（用于动态调整损失权重）
        model.current_epoch = epoch
        
        # 每10次保存模型并测试
        if epoch % 10 == 0:
            print(f'\n保存模型 (Epoch {epoch})...')
            model.save(epoch)
            
            print(f'测试模型 (Epoch {epoch})...')
            test_model(model, test_data_path, epoch, opt)
            # 测试后清理内存
            clear_memory()
        
        # 保存最新模型
        model.save('latest')
        
        epoch_time = time.time() - epoch_start_time
        print(f'\nEpoch {epoch}/{num_epochs} 完成 - 耗时: {epoch_time:.2f}秒')
        print(f'平均损失 - G_A2B: {epoch_losses["G_A2B"]:.4f}, G_B2A: {epoch_losses["G_B2A"]:.4f}, '
              f'D_A: {epoch_losses["D_A"]:.4f}, D_B: {epoch_losses["D_B"]:.4f}')
        
        # 每个epoch结束后清理内存
        clear_memory()
    
    writer.close()
    # 最终清理内存
    clear_memory()
    print('训练完成！')


if __name__ == '__main__':
    train()