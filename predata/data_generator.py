#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jan 10 11:05:28 2024

@author: sjf
"""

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

import gc

# 获取项目根路径（从 train_options 读取默认值）
def get_project_root(opt=None):
    """获取项目根路径，优先从 opt.project_root 读取，否则使用默认值"""
    if opt is not None and hasattr(opt, 'project_root'):
        return opt.project_root
    # 默认值（与 train_options.py 中的默认值保持一致）
    return '/home/data4/FSA/cyclegan8'

def seed_torch(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.


class DataGenerator():
    '''训练数据生成 - 支持不配对数据训练'''

    def __init__(self, opt, item, is_train=True, is_validation=True):
        # self.is_training = opt.is_Train
        self.is_validation = is_validation
        self.is_train = is_train
        self.data = []
        self.batch_size = opt.batchSize
        print('item=', item)
        
        # 使用项目根路径
        project_root = get_project_root(opt)
        data_item_dir = os.path.join(project_root, 'data_input', 'train_pkldata', f'train_pkldata{item}.pkl')
        # 确保目录存在
        os.makedirs(os.path.dirname(data_item_dir), exist_ok=True)
        
        with open(data_item_dir, 'rb') as file_object:
            self.data = pickle.load(file_object)
        if is_train:
            random.shuffle(self.data)
        self.count = 0
        self.data_nums = len(self.data)
        print(self.data_nums)
        self.ground_truth = []
        self.simulate_image0 = []
        self.simulate_image1 = []
        self.simulate_image2 = []
        self.simulate_image3 = []
        self.simulate_image4 = []
        self.simulate_image5 = []
        self.simulate_image6 = []
        self.simulate_image7 = []
        # self.simulate_image8 = []
        # self.simulate_image9 = []
        # self.simulate_image8 = []

        for i in range(self.data_nums):
            self.ground_truth.append(self.data[i].ground_truth)

            self.simulate_image0.append(self.data[i].simulate_image0)
            # print('self.simulate_image0:', self.simulate_image0)
            self.simulate_image1.append(self.data[i].simulate_image1)
            self.simulate_image2.append(self.data[i].simulate_image2)
            self.simulate_image3.append(self.data[i].simulate_image3)
            self.simulate_image4.append(self.data[i].simulate_image4)
            self.simulate_image5.append(self.data[i].simulate_image5)
            self.simulate_image6.append(self.data[i].simulate_image6)
            self.simulate_image7.append(self.data[i].simulate_image7)
            # self.simulate_image8.append(self.data[i].simulate_image8)
            # self.simulate_image9.append(self.data[i].simulate_image9)
            # self.simulate_image8.append(self.data[i].simulate_image8)
        
        # 创建不配对的ground_truth索引
        # 第一个样本使用第二个样本的real_img，以此类推，最后一个样本使用自身的
        self.ground_truth_indices = []
        for i in range(self.data_nums):
            if i < self.data_nums - 1:
                # 使用下一个样本的ground_truth
                self.ground_truth_indices.append(i + 1)
            else:
                # 最后一个样本使用自身的ground_truth
                self.ground_truth_indices.append(i)
        
        print(f'数据配对信息：共{self.data_nums}个样本，使用不配对训练模式')
        print(f'示例：样本0使用样本{self.ground_truth_indices[0]}的ground_truth，样本{self.data_nums-1}使用样本{self.ground_truth_indices[-1]}的ground_truth')

    # 得到batch数据
    def forward(self, opt):
        train_data_transforms = transforms.Compose([
            # transforms.Resize([1600,1600]),
            transforms.ToTensor(),
        ])
        test_data_transforms = transforms.Compose([
            # transforms.Resize([512,512]),
            transforms.ToTensor(),
        ])
        gt_data_transforms = transforms.Compose([
            # transforms.Resize([2048,3072]),
            transforms.ToTensor(),
        ])

        self.simulate_image00 = []
        self.simulate_image10 = []
        self.simulate_image20 = []
        self.simulate_image30 = []
        self.simulate_image40 = []
        self.simulate_image50 = []
        self.simulate_image60 = []
        self.simulate_image70 = []
        # self.simulate_image80 = []
        # self.simulate_image90 = []

        self.ground_truth0 = []

        simulate_image_batch = [[], [], [], [], [], [], [], []]
        ground_trunth_batch = []

        number = np.random.randint(314159)
        if self.count + self.batch_size > self.data_nums and self.count < self.data_nums:
            for i in range(self.count, self.data_nums):
                if self.is_train:
                    PIL_image = Image.fromarray(
                        np.uint8(self.simulate_image0[i] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed=number)
                    self.simulate_image00 = train_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(
                        np.uint8(self.simulate_image1[i] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed=number)
                    self.simulate_image10 = train_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(
                        np.uint8(self.simulate_image2[i] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed=number)
                    self.simulate_image20 = train_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(
                        np.uint8(self.simulate_image3[i] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed=number)
                    self.simulate_image30 = train_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(
                        np.uint8(self.simulate_image4[i] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed=number)
                    self.simulate_image40 = train_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(
                        np.uint8(self.simulate_image5[i] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed=number)
                    self.simulate_image50 = train_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(
                        np.uint8(self.simulate_image6[i] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed=number)
                    self.simulate_image60 = train_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(
                        np.uint8(self.simulate_image7[i] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed=number)
                    self.simulate_image70 = train_data_transforms(PIL_image)
                    # PIL_image = Image.fromarray(np.uint8(self.simulate_image8[i]*255)) # 这里ndarray_image为原来的numpy数组类型的输入
                    # seed_torch(seed = number)
                    # self.simulate_image80 = train_data_transforms(PIL_image)
                    # PIL_image = Image.fromarray(np.uint8(self.simulate_image9[i]*255)) # 这里ndarray_image为原来的numpy数组类型的输入
                    # seed_torch(seed = number)
                    # self.simulate_image90 = train_data_transforms(PIL_image)

                    # 使用不配对的ground_truth索引
                    gt_idx = self.ground_truth_indices[i]
                    PIL_image = Image.fromarray(np.uint8(self.ground_truth[gt_idx] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed=number)
                    self.ground_truth0 = gt_data_transforms(PIL_image)

                    # PIL_image = Image.fromarray(np.uint8(self.real_b[i]*255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    # seed_torch(seed = number)
                    # self.real_b0= train_data_transforms(PIL_image)
                else:
                    PIL_image = Image.fromarray(
                        np.uint8(self.simulate_image0[i] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed=number)
                    self.simulate_image00 = test_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(
                        np.uint8(self.simulate_image1[i] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed=number)
                    self.simulate_image10 = test_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(
                        np.uint8(self.simulate_image2[i] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed=number)
                    self.simulate_image20 = test_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(
                        np.uint8(self.simulate_image3[i] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed=number)
                    self.simulate_image30 = test_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(
                        np.uint8(self.simulate_image4[i] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed=number)
                    self.simulate_image40 = test_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(
                        np.uint8(self.simulate_image5[i] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed=number)
                    self.simulate_image50 = test_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(
                        np.uint8(self.simulate_image6[i] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed=number)
                    self.simulate_image60 = test_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(
                        np.uint8(self.simulate_image7[i] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed=number)
                    self.simulate_image70 = test_data_transforms(PIL_image)
                    # PIL_image = Image.fromarray(np.uint8(self.simulate_image8[i]*255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    # seed_torch(seed = number)
                    # self.simulate_image80 = test_data_transforms(PIL_image)
                    # PIL_image = Image.fromarray(np.uint8(self.simulate_image9[i]*255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    # seed_torch(seed = number)
                    # self.simulate_image90 = test_data_transforms(PIL_image)

                    # 使用不配对的ground_truth索引
                    gt_idx = self.ground_truth_indices[i]
                    PIL_image = Image.fromarray(np.uint8(self.ground_truth[gt_idx] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed=number)
                    self.ground_truth0 = gt_data_transforms(PIL_image)  # array_image为原来的numpy数组类型的输入

                    # PIL_image = Image.fromarray(np.uint8(self.real_b[i]*255) ) # 这里ndarray_image为原来的numpy数组类型的输入
                    # seed_torch(seed = number)
                    # self.real_b0 = test_data_transforms(PIL_image)#array_image为原来的numpy数组类型的输入

                simulate_image_batch[0].append(self.simulate_image00)
                simulate_image_batch[1].append(self.simulate_image10)
                simulate_image_batch[2].append(self.simulate_image20)
                simulate_image_batch[3].append(self.simulate_image30)
                simulate_image_batch[4].append(self.simulate_image40)
                simulate_image_batch[5].append(self.simulate_image50)
                simulate_image_batch[6].append(self.simulate_image60)
                simulate_image_batch[7].append(self.simulate_image70)
                # simulate_image_batch[8].append(self.simulate_image80)
                # simulate_image_batch[9].append(self.simulate_image90)
                ground_trunth_batch.append(self.ground_truth0)

            self.count += 1

        for i in range(self.count, self.count + self.batch_size):

            if self.is_train:
                PIL_image = Image.fromarray(np.uint8(self.simulate_image0[i] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                seed_torch(seed=number)
                self.simulate_image00 = train_data_transforms(PIL_image)
                PIL_image = Image.fromarray(np.uint8(self.simulate_image1[i] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                seed_torch(seed=number)
                self.simulate_image10 = train_data_transforms(PIL_image)
                PIL_image = Image.fromarray(np.uint8(self.simulate_image2[i] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                seed_torch(seed=number)
                self.simulate_image20 = train_data_transforms(PIL_image)
                PIL_image = Image.fromarray(np.uint8(self.simulate_image3[i] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                seed_torch(seed=number)
                self.simulate_image30 = train_data_transforms(PIL_image)
                PIL_image = Image.fromarray(np.uint8(self.simulate_image4[i] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                seed_torch(seed=number)
                self.simulate_image40 = train_data_transforms(PIL_image)
                PIL_image = Image.fromarray(np.uint8(self.simulate_image5[i] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                seed_torch(seed=number)
                self.simulate_image50 = train_data_transforms(PIL_image)
                PIL_image = Image.fromarray(np.uint8(self.simulate_image6[i] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                seed_torch(seed=number)
                self.simulate_image60 = train_data_transforms(PIL_image)
                PIL_image = Image.fromarray(np.uint8(self.simulate_image7[i] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                seed_torch(seed=number)
                self.simulate_image70 = train_data_transforms(PIL_image)
                # PIL_image = Image.fromarray(np.uint8(self.simulate_image8[i]*255)) # 这里ndarray_image为原来的numpy数组类型的输入
                # seed_torch(seed = number)
                # self.simulate_image80 = train_data_transforms(PIL_image)
                # PIL_image = Image.fromarray(np.uint8(self.simulate_image9[i]*255)) # 这里ndarray_image为原来的numpy数组类型的输入
                # seed_torch(seed = number)
                # self.simulate_image90 = train_data_transforms(PIL_image)

                PIL_image = Image.fromarray(np.uint8(self.ground_truth[i] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                seed_torch(seed=number)
                self.ground_truth0 = gt_data_transforms(PIL_image)
            else:
                PIL_image = Image.fromarray(np.uint8(self.simulate_image0[i] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                seed_torch(seed=number)
                self.simulate_image00 = test_data_transforms(PIL_image)
                PIL_image = Image.fromarray(np.uint8(self.simulate_image1[i] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                seed_torch(seed=number)
                self.simulate_image10 = test_data_transforms(PIL_image)
                PIL_image = Image.fromarray(np.uint8(self.simulate_image2[i] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                seed_torch(seed=number)
                self.simulate_image20 = test_data_transforms(PIL_image)
                PIL_image = Image.fromarray(np.uint8(self.simulate_image3[i] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                seed_torch(seed=number)
                self.simulate_image30 = test_data_transforms(PIL_image)
                PIL_image = Image.fromarray(np.uint8(self.simulate_image4[i] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                seed_torch(seed=number)
                self.simulate_image40 = test_data_transforms(PIL_image)
                PIL_image = Image.fromarray(np.uint8(self.simulate_image5[i] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                seed_torch(seed=number)
                self.simulate_image50 = test_data_transforms(PIL_image)
                PIL_image = Image.fromarray(np.uint8(self.simulate_image6[i] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                seed_torch(seed=number)
                self.simulate_image60 = test_data_transforms(PIL_image)
                PIL_image = Image.fromarray(np.uint8(self.simulate_image7[i] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                seed_torch(seed=number)
                self.simulate_image70 = test_data_transforms(PIL_image)
                # PIL_image = Image.fromarray(np.uint8(self.simulate_image8[i]*255))  # 这里ndarray_image为原来的numpy数组类型的输入
                # seed_torch(seed = number)
                # self.simulate_image80 = test_data_transforms(PIL_image)
                # PIL_image = Image.fromarray(np.uint8(self.simulate_image9[i]*255))  # 这里ndarray_image为原来的numpy数组类型的输入
                # seed_torch(seed = number)
                # self.simulate_image90 = test_data_transforms(PIL_image)

                # 使用不配对的ground_truth索引
                gt_idx = self.ground_truth_indices[i]
                PIL_image = Image.fromarray(np.uint8(self.ground_truth[gt_idx] * 255))  # 这里ndarray_image为原来的numpy数组类型的输入
                seed_torch(seed=number)
                self.ground_truth0 = gt_data_transforms(PIL_image)  # array_image为原来的numpy数组类型的输入
            simulate_image_batch[0].append(self.simulate_image00)
            simulate_image_batch[1].append(self.simulate_image10)
            simulate_image_batch[2].append(self.simulate_image20)
            simulate_image_batch[3].append(self.simulate_image30)
            simulate_image_batch[4].append(self.simulate_image40)
            simulate_image_batch[5].append(self.simulate_image50)
            simulate_image_batch[6].append(self.simulate_image60)
            simulate_image_batch[7].append(self.simulate_image70)
            # simulate_image_batch[8].append(self.simulate_image80)
            # simulate_image_batch[9].append(self.simulate_image90)
            ground_trunth_batch.append(self.ground_truth0)

        self.count = self.count + self.batch_size
        print(self.count)
        if self.count >= self.data_nums:
            self.count = 0
            del self.data
            gc.collect()  # Explicitly call garbage collector
            del self.simulate_image0
            gc.collect()  # Explicitly call garbage collector
            del self.simulate_image1
            gc.collect()  # Explicitly call garbage collector
            del self.simulate_image2
            gc.collect()  # Explicitly call garbage collector
            del self.simulate_image3
            gc.collect()  # Explicitly call garbage collector
            del self.simulate_image4
            gc.collect()  # Explicitly call garbage collector
            del self.simulate_image5
            del self.simulate_image6
            del self.simulate_image7
            # del self.simulate_image8
            del self.ground_truth
            gc.collect()  # Explicitly call garbage collector

        return ground_trunth_batch, simulate_image_batch
