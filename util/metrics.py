import torch
import torch.nn.functional as F
from math import exp


def PSNR(img1, img2, data_range=1.0):
    """
    计算两幅图像的峰值信噪比 (PSNR)
    :param img1: 生成图像 (Tensor, shape [B, C, H, W], 范围 [0, data_range])
    :param img2: 真实图像 (Tensor, shape 必须与 img1 相同)
    :param data_range: 像素值范围 (默认1.0，即图像已归一化到 [0,1])
    :return: PSNR 值 (标量)
    """
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:  # 完全相同时返回无穷大
        return float('inf')
    return 10 * torch.log10(data_range ** 2 / mse)


def gaussian(window_size, sigma):
    """生成高斯核权重"""
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / (2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()


def create_window(window_size, channel, sigma=1.5):
    """创建SSIM计算所需的高斯窗口"""
    _1D_window = gaussian(window_size, sigma).unsqueeze(1)  # [window_size, 1]
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)  # [1, 1, window_size, window_size]
    return _2D_window.expand(channel, 1, window_size, window_size).contiguous()


def SSIM(img1, img2, window_size=11, data_range=1.0, sigma=1.5):
    """
    计算两幅图像的结构相似性指数 (SSIM)
    :param img1: 生成图像 (Tensor, shape [B, C, H, W], 范围 [0, data_range])
    :param img2: 真实图像 (Tensor, shape 必须与 img1 相同)
    :param window_size: 高斯核大小 (默认11)
    :param data_range: 像素值范围 (默认1.0)
    :param sigma: 高斯核标准差 (默认1.5)
    :return: SSIM 值 (标量)
    """
    (_, channel, height, width) = img1.size()

    # 确保窗口大小不超过图像尺寸
    window_size = min(window_size, height, width)

    # 创建高斯窗口
    window = create_window(window_size, channel, sigma).to(img1.device)

    # 计算均值、方差、协方差
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    # SSIM公式
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    return ssim_map.mean()