'''
使用item定义加载哪些pkl文件，将对象加载到data[ob0,ob1,ob2....]列表中
当批次大小为1时，返回的数据结构是：

ground_trunth_batch：包含1个 [C, 1600, 1600] Tensor 的列表

simulate_image_batch：包含9个列表的列表，每个子列表包含1个 [C, 1024, 1024] Tensor

关键问题：输入和输出的尺寸不匹配（1024×1024 vs 1600×1600），需要在训练前解决这个问题
'''
import pickle
import random
import matplotlib.pyplot as plt
import cv2
import math
import torch.utils.data as Data
import torchvision.transforms as transforms
import numpy as np
import torch
import os
import time
from PIL import Image
from . import datasets_processing
def seed_torch(seed):
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed(seed)
	torch.cuda.manual_seed_all(seed) # if you are using multi-GPU.

# 获取项目根路径（从 train_options 读取默认值）
def get_project_root(opt=None):
    """获取项目根路径，优先从 opt.project_root 读取，否则使用默认值"""
    if opt is not None and hasattr(opt, 'project_root'):
        return opt.project_root
    # 默认值（与 train_options.py 中的默认值保持一致）
    return '/home/data4/FSA/cyclegan8'

#在pkl文件中载入数据加载到data[ob0,ob1,ob3]：
def load_data(items,is_train=True,is_validation=True, opt=None):
    data = []
    project_root = get_project_root(opt)
    for item in items:
        data_item_dir = os.path.join(project_root, 'data_input', 'train_pkldata', f'train_pkldata{item}.pkl')
        # 确保目录存在
        os.makedirs(os.path.dirname(data_item_dir), exist_ok=True)
        with open(data_item_dir, 'rb') as file_object:
             data = data + list(pickle.load(file_object))
    return data
# item指定加载哪些pkl
class DataGenerator():
    '''训练数据生成'''
    def __init__(self, opt, items,is_train = True, is_validation =True):
        #self.is_training = opt.is_Train
        self.is_validation = is_validation
        self.is_train = is_train
        self.data = load_data(items,self.is_train,self.is_validation, opt)
        random.shuffle(self.data)
        self.batch_size = opt.batchSize
        self.data_nums = len(self.data)

        self.count = 0
        self.input_images = []
        self.output_images = []

        for i in range(self.data_nums):
            self.input_images.append(self.data[i].input)
            self.output_images.append(self.data[i].output)
            
         
    #得到batch数据
    def forward(self,opt):
        # CycleGAN标准：将图像归一化到[-1, 1]范围
        train_data_transforms = transforms.Compose([
            transforms.ToTensor(),  # [0, 255] -> [0, 1]
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # [0, 1] -> [-1, 1]
        ])
        test_data_transforms = transforms.Compose([
            transforms.ToTensor(),  # [0, 255] -> [0, 1]
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # [0, 1] -> [-1, 1]
        ])
        
        input_batch = []
        output_batch = []
 
        number = np.random.randint(314159)
        
        # 判断是否是最后一个批次
        if self.count + self.batch_size > self.data_nums and self.count < self.data_nums:
            for i in range(self.count,self.data_nums):
                # 处理input图像（3通道）
                input_img = self.input_images[i]
                if len(input_img.shape) == 3 and input_img.shape[2] == 3:
                    # HWC格式，转换为PIL Image
                    PIL_input = Image.fromarray(np.uint8(input_img*255))
                else:
                    # 如果是CHW格式，需要转换
                    if input_img.shape[0] == 3:
                        input_img = np.transpose(input_img, (1, 2, 0))
                    PIL_input = Image.fromarray(np.uint8(input_img*255))
                
                # 处理output图像（3通道）
                output_img = self.output_images[i]
                if len(output_img.shape) == 3 and output_img.shape[2] == 3:
                    # HWC格式，转换为PIL Image
                    PIL_output = Image.fromarray(np.uint8(output_img*255))
                else:
                    # 如果是CHW格式，需要转换
                    if output_img.shape[0] == 3:
                        output_img = np.transpose(output_img, (1, 2, 0))
                    PIL_output = Image.fromarray(np.uint8(output_img*255))
                
                if self.is_train:
                    seed_torch(seed = number)
                    input_tensor = train_data_transforms(PIL_input)
                    seed_torch(seed = number)
                    output_tensor = train_data_transforms(PIL_output)
                else: 
                    seed_torch(seed = number)
                    input_tensor = test_data_transforms(PIL_input)
                    seed_torch(seed = number)
                    output_tensor = test_data_transforms(PIL_output)
                
                input_batch.append(input_tensor)
                output_batch.append(output_tensor)
            
            self.count += 1
        
        # 数据打乱
        if self.count == self.data_nums:
            self.count = 0
            number1 = np.random.randint(3141590)
            if self.is_train:
                seed_torch(seed = number1)
                # 使用相同的随机种子打乱，保持input和output的对应关系
                indices = list(range(len(self.input_images)))
                random.shuffle(indices)
                self.input_images = [self.input_images[i] for i in indices]
                self.output_images = [self.output_images[i] for i in indices]
        
        # 处理正常批次
        for i in range(self.count, self.count + self.batch_size):
            # 处理input图像（3通道）
            input_img = self.input_images[i]
            if len(input_img.shape) == 3 and input_img.shape[2] == 3:
                PIL_input = Image.fromarray(np.uint8(input_img*255))
            else:
                if input_img.shape[0] == 3:
                    input_img = np.transpose(input_img, (1, 2, 0))
                PIL_input = Image.fromarray(np.uint8(input_img*255))
            
            # 处理output图像（3通道）
            output_img = self.output_images[i]
            if len(output_img.shape) == 3 and output_img.shape[2] == 3:
                PIL_output = Image.fromarray(np.uint8(output_img*255))
            else:
                if output_img.shape[0] == 3:
                    output_img = np.transpose(output_img, (1, 2, 0))
                PIL_output = Image.fromarray(np.uint8(output_img*255))
            
            if self.is_train:
                seed_torch(seed = number)
                input_tensor = train_data_transforms(PIL_input)
                seed_torch(seed = number)
                output_tensor = train_data_transforms(PIL_output)
            else: 
                seed_torch(seed = number)
                input_tensor = test_data_transforms(PIL_input)
                seed_torch(seed = number)
                output_tensor = test_data_transforms(PIL_output)
            
            input_batch.append(input_tensor)
            output_batch.append(output_tensor)

        self.count = self.count + self.batch_size
        return output_batch, input_batch  # 返回(output, input)，对应(real_B, real_A)
