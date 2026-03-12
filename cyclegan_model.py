import numpy as np
import torch
import os
from collections import OrderedDict
from torch.autograd import Variable
from losses import init_loss
import model
import torch.nn as nn
import matplotlib.pyplot as plt
from util import util
from torch.cuda.amp import autocast, GradScaler
# 统一GPU配置 - 从配置文件读取（如果还没有设置）
# 注意：如果调用脚本已经导入了gpu_config，这里不需要再次设置
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    import gpu_config

class CycleGAN(nn.Module):
    def name(self):
        return 'CycleGAN'
    
    def __init__(self, opt):
        super(CycleGAN, self).__init__()
        self.opt = opt
        self.gpu_ids = opt.gpu_ids
        self.isTrain = opt.isTrain
        self.Tensor = torch.cuda.FloatTensor if self.gpu_ids else torch.Tensor
        self.save_dir = os.path.join(opt.checkpoints_dir, opt.name)
        
        # 定义两个生成器
        # G_A2B: 从input(3通道)到output(3通道)
        self.netG_A2B = model.encoder_3ch(self.gpu_ids)  # 需要创建接受3通道输入的生成器
        # G_B2A: 从output(3通道)到input(3通道)
        self.netG_B2A = model.encoder_3ch(self.gpu_ids)  # 使用相同的3通道生成器
        
        # 定义两个判别器
        # D_A: 判别input图像是否为真实（3通道输入）
        from model import Discriminator
        self.netD_A = Discriminator(input_nc=3, gpu_ids=self.gpu_ids)
        if len(self.gpu_ids) > 0:
            self.netD_A.cuda(self.gpu_ids[0])
        # D_B: 判别output图像是否为真实（3通道输入）
        self.netD_B = Discriminator(input_nc=3, gpu_ids=self.gpu_ids)
        if len(self.gpu_ids) > 0:
            self.netD_B.cuda(self.gpu_ids[0])
        
        # 加载预训练模型（如果需要）
        if opt.continue_train:
            epoch_label = opt.which_epoch if hasattr(opt, 'which_epoch') and opt.which_epoch != 'latestpre' else 'latest'
            if epoch_label == 'latest':
                # 查找最新的模型文件
                checkpoint_dir = os.path.join(self.save_dir)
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
                            epoch_label = str(max(epoch_numbers))
                            print(f'找到最新模型：epoch {epoch_label}')
            
            print(f'加载模型：epoch {epoch_label}')
            self.load_network(self.netG_A2B, 'G_A2B', epoch_label)
            self.load_network(self.netG_B2A, 'G_B2A', epoch_label)
            self.load_network(self.netD_A, 'D_A', epoch_label)
            self.load_network(self.netD_B, 'D_B', epoch_label)
        
        if self.isTrain:
            self.old_lr = opt.lr
            # 初始化优化器
            # 生成器使用较低的学习率，判别器使用较高的学习率（标准CycleGAN设置）
            self.optimizer_G = torch.optim.Adam(
                list(self.netG_A2B.parameters()) + list(self.netG_B2A.parameters()),
                lr=opt.lr, betas=(opt.beta1, 0.999))
            # 判别器可以使用稍高的学习率
            disc_lr = opt.lr * 2.0  # 判别器学习率是生成器的2倍
            self.optimizer_D_A = torch.optim.Adam(self.netD_A.parameters(), 
                                                   lr=disc_lr, betas=(opt.beta1, 0.999))
            self.optimizer_D_B = torch.optim.Adam(self.netD_B.parameters(), 
                                                   lr=disc_lr, betas=(opt.beta1, 0.999))
            
            # 定义损失函数
            self.perceptual_loss, self.gan_loss = init_loss(self.opt, self.Tensor)
            self.criterionCycle = nn.L1Loss()
            self.criterionIdt = nn.L1Loss()
            
            # CycleGAN损失权重（从 train_options.py 读取，默认值与 train_options.py 保持一致）
            self.lambda_A = opt.lambda_A if hasattr(opt, 'lambda_A') else 1.0
            self.lambda_B = opt.lambda_B if hasattr(opt, 'lambda_B') else 1.0
            self.lambda_identity = opt.identity if hasattr(opt, 'identity') else 1.0
            self.current_epoch = 0  # 用于动态调整损失权重
    
    def set_input(self, real_A, real_B):
        """设置输入数据
        real_A: 3通道input图像 (B, 3, H, W)
        real_B: 3通道output图像 (B, 3, H, W)
        """
        # 确保所有输入数据都在GPU上
        if self.gpu_ids:
            self.real_A = real_A.cuda(self.gpu_ids[0])
            self.real_B = real_B.cuda(self.gpu_ids[0])
        else:
            self.real_A = real_A
            self.real_B = real_B
    
    def pca_reduce_channels(self, input_tensor, target_channels=3):
        """
        使用PCA将8通道图像降维到3通道
        input_tensor: [B, 8, H, W]
        output: [B, 3, H, W]
        使用PyTorch实现以提高效率
        """
        B, C, H, W = input_tensor.shape
        device = input_tensor.device
        
        # 将图像reshape为 [B, H*W, C]
        input_flat = input_tensor.permute(0, 2, 3, 1).reshape(B, H*W, C)
        
        # 对每个batch分别进行PCA（使用SVD）
        output_list = []
        for b in range(B):
            batch_data = input_flat[b]  # [H*W, C]
            # 中心化
            mean = batch_data.mean(dim=0, keepdim=True)
            centered = batch_data - mean
            
            # SVD分解
            U, S, V = torch.svd(centered)
            
            # 取前target_channels个主成分
            components = V[:, :target_channels]  # [C, target_channels]
            
            # 投影
            reduced = torch.matmul(centered, components)  # [H*W, target_channels]
            
            # reshape回 [H, W, target_channels]
            reduced = reduced.reshape(H, W, target_channels)
            output_list.append(reduced)
        
        # 合并并转换为 [B, target_channels, H, W]
        output = torch.stack(output_list, dim=0).permute(0, 3, 1, 2)
        return output
    
    def expand_channels(self, input_tensor, target_channels=8):
        """
        将3通道图像通过拼接5个全0通道扩展为8通道
        input_tensor: [B, 3, H, W]
        output: [B, 8, H, W]
        """
        B, C, H, W = input_tensor.shape
        # 创建5个全0通道
        zero_channels = torch.zeros(B, target_channels - C, H, W, device=input_tensor.device, dtype=input_tensor.dtype)
        # 拼接
        expanded = torch.cat([input_tensor, zero_channels], dim=1)
        return expanded
    
    def forward(self):
        """完整的前向传播，包括循环一致性
        real_A: 3通道input图像
        real_B: 3通道output图像
        """
        # A -> B (input -> output)
        self.fake_B = self.netG_A2B(self.real_A)
        
        # B -> A (output -> input)
        self.fake_A = self.netG_B2A(self.real_B)
        
        # 循环一致性：A -> B -> A
        self.rec_A = self.netG_B2A(self.fake_B)
        
        # 循环一致性：B -> A -> B
        self.rec_B = self.netG_A2B(self.fake_A)
    
    def backward_D_basic(self, netD, real, fake):
        """判别器基础反向传播"""
        # 真实图像和生成图像
        loss_D = self.gan_loss.get_loss(netD, fake, real)
        return loss_D
    
    def backward_D_A(self):
        """判别器A的反向传播"""
        # 判别input图像
        # real_A: 真实的input图像（3通道）
        # fake_A: 由G_B2A生成的假input图像（3通道）
        self.loss_D_A = self.backward_D_basic(self.netD_A, self.real_A, self.fake_A)
    
    def backward_D_B(self):
        """判别器B的反向传播"""
        # 判别HE染色图像
        fake_B = self.fake_B
        real_B = self.real_B
        self.loss_D_B = self.backward_D_basic(self.netD_B, real_B, fake_B)
    
    def backward_G(self):
        """生成器反向传播 - 完整的CycleGAN损失"""
        # ========== GAN损失 ==========
        # 从训练选项读取GAN损失权重
        gan_weight = self.opt.gan_weight if hasattr(self.opt, 'gan_weight') else 1.0
        
        # G_A2B应该欺骗D_B
        self.loss_G_A2B = self.gan_loss.get_g_loss(self.netD_B, self.fake_B, self.real_B) * gan_weight
        
        # G_B2A应该欺骗D_A
        self.loss_G_B2A = self.gan_loss.get_g_loss(self.netD_A, self.fake_A, self.real_A) * gan_weight
        
        # ========== 循环一致性损失 ==========
        # 在训练早期降低循环一致性损失权重，让生成器先学会生成多样化的图像
        # 前50个epoch逐渐增加权重，避免过早约束
        warmup_epochs = 50
        if hasattr(self, 'current_epoch') and self.current_epoch < warmup_epochs:
            cycle_weight_factor = self.current_epoch / warmup_epochs
        else:
            cycle_weight_factor = 1.0
        
        # A -> B -> A: rec_A应该与real_A相似
        # 确保尺寸匹配
        if self.rec_A.shape != self.real_A.shape:
            self.rec_A = torch.nn.functional.interpolate(self.rec_A, size=(self.real_A.shape[2], self.real_A.shape[3]), 
                                                          mode='bilinear', align_corners=False)
        self.loss_cycle_A = self.criterionCycle(self.rec_A, self.real_A) * self.lambda_A * cycle_weight_factor
        
        # B -> A -> B: rec_B应该与real_B相似
        # 确保尺寸匹配
        if self.rec_B.shape != self.real_B.shape:
            self.rec_B = torch.nn.functional.interpolate(self.rec_B, size=(self.real_B.shape[2], self.real_B.shape[3]), 
                                                          mode='bilinear', align_corners=False)
        self.loss_cycle_B = self.criterionCycle(self.rec_B, self.real_B) * self.lambda_B * cycle_weight_factor
        
        # ========== 身份损失（Identity Loss）==========
        if self.lambda_identity > 0:
            # 对于G_A2B：如果输入已经是目标域（output），应该输出相同的图像
            # 将real_B（output）作为G_A2B的输入，应该输出real_B
            idt_B = self.netG_A2B(self.real_B)
            # 确保尺寸匹配
            if idt_B.shape != self.real_B.shape:
                idt_B = torch.nn.functional.interpolate(idt_B, size=(self.real_B.shape[2], self.real_B.shape[3]), 
                                                          mode='bilinear', align_corners=False)
            self.loss_idt_B = self.criterionIdt(idt_B, self.real_B) * self.lambda_identity * self.lambda_B
            
            # 对于G_B2A：如果输入已经是目标域（input），应该输出相同的图像
            # 将real_A（input）作为G_B2A的输入，应该输出real_A
            idt_A = self.netG_B2A(self.real_A)
            # 确保尺寸匹配
            if idt_A.shape != self.real_A.shape:
                idt_A = torch.nn.functional.interpolate(idt_A, size=(self.real_A.shape[2], self.real_A.shape[3]), 
                                                              mode='bilinear', align_corners=False)
            self.loss_idt_A = self.criterionIdt(idt_A, self.real_A) * self.lambda_identity * self.lambda_A
        else:
            self.loss_idt_A = 0.0
            self.loss_idt_B = 0.0
        
        # ========== 感知损失（可选）==========
        # 从训练选项读取感知损失权重
        perceptual_weight = self.opt.perceptual_weight if hasattr(self.opt, 'perceptual_weight') else 1.0
        self.loss_perceptual = self.perceptual_loss.forward(self.fake_B, self.real_B) * perceptual_weight
        
        # ========== 总生成器损失 ==========
        # G_total = GAN损失 + 循环一致性损失 + 身份损失 + 感知损失
        self.loss_G = (self.loss_G_A2B + self.loss_G_B2A + 
                       self.loss_cycle_A + self.loss_cycle_B + 
                       self.loss_idt_A + self.loss_idt_B +
                       self.loss_perceptual)
        
        self.loss_G.backward()
    
    def optimize_parameters(self):
        """优化参数 - 完整的CycleGAN训练流程"""
        # 前向传播
        self.forward()
        
        # ========== 更新判别器 ==========
        # 更新判别器D_A
        self.set_requires_grad([self.netD_A], True)
        self.optimizer_D_A.zero_grad()
        self.backward_D_A()
        if hasattr(self, 'loss_D_A') and isinstance(self.loss_D_A, torch.Tensor):
            self.loss_D_A.backward()
        self.optimizer_D_A.step()
        
        # 更新判别器D_B
        self.set_requires_grad([self.netD_B], True)
        self.optimizer_D_B.zero_grad()
        self.backward_D_B()
        if hasattr(self, 'loss_D_B') and isinstance(self.loss_D_B, torch.Tensor):
            self.loss_D_B.backward()
        self.optimizer_D_B.step()
        
        # ========== 更新生成器 ==========
        self.set_requires_grad([self.netD_A, self.netD_B], False)
        self.optimizer_G.zero_grad()
        self.backward_G()
        # 梯度裁剪，防止梯度爆炸
        torch.nn.utils.clip_grad_norm_(self.netG_A2B.parameters(), max_norm=1.0)
        torch.nn.utils.clip_grad_norm_(self.netG_B2A.parameters(), max_norm=1.0)
        self.optimizer_G.step()
    
    def set_requires_grad(self, nets, requires_grad=False):
        """设置网络是否需要梯度"""
        if not isinstance(nets, list):
            nets = [nets]
        for net in nets:
            if net is not None:
                for param in net.parameters():
                    param.requires_grad = requires_grad
    
    def test(self):
        """测试模式"""
        with torch.no_grad():
            self.forward()
    
    def get_current_errors(self):
        """获取当前损失"""
        def safe_item(x):
            if x is None:
                return 0.0
            try:
                if isinstance(x, torch.Tensor):
                    if x.numel() == 1:
                        return x.item()
                    elif x.numel() > 0:
                        return x.mean().item()
                    else:
                        return 0.0
                elif isinstance(x, (int, float)):
                    return float(x)
                else:
                    return 0.0
            except (AttributeError, RuntimeError, ValueError) as e:
                # 如果出现任何错误，返回0.0
                return 0.0
        
        return OrderedDict([
            ('G_A2B', safe_item(getattr(self, 'loss_G_A2B', None))),
            ('G_B2A', safe_item(getattr(self, 'loss_G_B2A', None))),
            ('D_A', safe_item(getattr(self, 'loss_D_A', None))),
            ('D_B', safe_item(getattr(self, 'loss_D_B', None))),
            ('Cycle_A', safe_item(getattr(self, 'loss_cycle_A', None))),
            ('Cycle_B', safe_item(getattr(self, 'loss_cycle_B', None))),
            ('Idt_A', safe_item(getattr(self, 'loss_idt_A', None))),
            ('Idt_B', safe_item(getattr(self, 'loss_idt_B', None))),
            ('Perceptual', safe_item(getattr(self, 'loss_perceptual', None))),
            ('G_total', safe_item(getattr(self, 'loss_G', None)))
        ])
    
    def get_current_visuals(self):
        """获取当前可视化结果"""
        # 将8个输入波段合并显示
        b1, b2, b3, b4, b5, b6, b7, b8, result, real_rgb = util.tensor2im(
            self.input_1.data, self.input_2.data, self.input_3.data, self.input_4.data,
            self.input_5.data, self.input_6.data, self.input_7.data, self.input_8.data,
            self.fake_B.data, self.real_B.data)
        return OrderedDict([
            ('b1', b1), ('b2', b2), ('b3', b3), ('b4', b4),
            ('b5', b5), ('b6', b6), ('b7', b7), ('b8', b8),
            ('result', result), ('gt', real_rgb)
        ])
    
    def save(self, label):
        """保存模型"""
        self.save_network(self.netG_A2B, 'G_A2B', label, self.gpu_ids)
        self.save_network(self.netG_B2A, 'G_B2A', label, self.gpu_ids)
        self.save_network(self.netD_A, 'D_A', label, self.gpu_ids)
        self.save_network(self.netD_B, 'D_B', label, self.gpu_ids)
    
    def save_network(self, network, network_label, epoch_label, gpu_ids):
        """保存网络"""
        save_filename = '%s_net_%s.pth' % (epoch_label, network_label)
        save_path = os.path.join(self.save_dir, save_filename)
        torch.save(network.cpu().state_dict(), save_path)
        if len(gpu_ids) and torch.cuda.is_available():
            network.cuda(gpu_ids[0])
    
    def load_network(self, network, network_label, epoch_label):
        """加载网络"""
        save_filename = '%s_net_%s.pth' % (epoch_label, network_label)
        save_path = os.path.join(self.save_dir, save_filename)
        if os.path.exists(save_path):
            network.load_state_dict(torch.load(save_path))
            print(f'Loaded {save_path}')
        else:
            print(f'Warning: {save_path} not found, using random initialization')

