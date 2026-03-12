# -*- coding: utf-8 -*-
"""
GPU配置统一管理文件
所有脚本的GPU设置都从这里读取，只需修改这一个文件即可
"""
import os

# ========== GPU配置 ==========
# 物理GPU ID（系统实际看到的GPU编号）
# 例如：如果系统有8块GPU（0-7），想使用第7块GPU，设置为 '6'
PHYSICAL_GPU_ID = '3'  # 修改这里即可改变所有脚本使用的GPU

# 注意：
# 1. 设置 CUDA_VISIBLE_DEVICES 后，PyTorch只能看到这一块GPU，索引变为0
# 2. 因此在使用时，gpu_ids 应该设置为 [0]
# 3. 如果要在多个脚本中使用不同的GPU，可以分别设置不同的值

# ========== 自动设置环境变量 ==========
# 必须在导入torch之前设置
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = PHYSICAL_GPU_ID

# ========== 导出配置 ==========
# PyTorch可见的GPU索引（设置CUDA_VISIBLE_DEVICES后，总是从0开始）
PYTORCH_GPU_ID = 0

