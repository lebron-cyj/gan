# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
遍历每个mat文件，提取每个mat文件数据
将提取到的数据保存为类对象，每20个类对象存储到[]中
每20个类对象保存为pkl，命名0.pkl,1.pkl
"""
import pickle
import scipy.io
import h5py  # 添加h5py用于读取v7.3格式的mat文件
import os
import random
import math
import numpy as np
import sys
import glob
import matplotlib.pyplot as plt
import gc  # Import garbage collector interface


class TrainingData():
    def __init__(self, input_image, output_image):
        self.input = input_image  # 3通道输入图像
        self.output = output_image  # 3通道输出图像


class SpectralData():
    '''数据类，导入数据等'''

    def __init__(self, spec_direction):
        # self.spec_names = sorted(os.listdir(spec_direction))
        self.spec_names = glob.glob(os.path.join(spec_direction, '*'))  # 获取该路径下的所有文件及其子目录
        self.spectral_datas = []
        self.spec_direction = spec_direction
        print(f"找到 {len(self.spec_names)} 个文件")
        # 打印前几个文件作为示例
        for i, name in enumerate(self.spec_names[:5]):
            print(f"  示例文件 {i+1}: {os.path.basename(name)}")

    def load(self, datas, record_dir):
        datas = []
        j = 0
        load_count = 0
        
        # 确保记录目录存在
        os.makedirs(os.path.dirname(record_dir), exist_ok=True)
        
        # 读取数据
        for name in self.spec_names:
            print(f"正在处理文件 {load_count+1}/{len(self.spec_names)}: {os.path.basename(name)}")
            load_count += 1
            
            if load_count % 20 == 0:
                print('now we are loading ', load_count, ' data')  # 每20批次显示数据
            
            try:
                # 尝试用scipy.io.loadmat读取
                matlab_data = scipy.io.loadmat(name)
                print(f"  使用scipy.io.loadmat成功读取")
            except NotImplementedError as e:
                # 如果是v7.3格式，使用h5py读取
                if "Please use HDF reader for matlab v7.3" in str(e):
                    print(f"  检测到v7.3格式，使用h5py读取")
                    matlab_data = self._load_mat_v7_3(name)
                else:
                    # 其他错误，继续抛出
                    raise
            
            # 从mat文件读取input和output键
            # 根据你的描述，使用gt_1作为input，gt_paraffin_1作为output
            input_image = None
            output_image = None
            
            # 尝试不同的变量名组合
            if 'gt_1' in matlab_data and 'gt_paraffin_1' in matlab_data:
                input_image = matlab_data['gt_1']  # 作为输入
                output_image = matlab_data['gt_paraffin_1']  # 作为输出
                print(f"  使用gt_1作为input，gt_paraffin_1作为output")
            elif 'input' in matlab_data and 'output' in matlab_data:
                input_image = matlab_data['input']
                output_image = matlab_data['output']
                print(f"  使用input和output作为变量名")
            else:
                # 打印可用的变量名
                print(f"  警告: 文件 {os.path.basename(name)} 中未找到预期的变量")
                print(f"  可用变量: {list(matlab_data.keys())}")
                # 尝试找到包含3个维度的变量
                for key, value in matlab_data.items():
                    if not key.startswith('__') and hasattr(value, 'shape'):
                        print(f"    变量 {key}: 形状 {value.shape}, 数据类型 {value.dtype}")
                continue
            
            if input_image is None or output_image is None:
                print(f"  错误: 未能从文件 {os.path.basename(name)} 中读取图像数据")
                continue
            
            # 打印读取到的图像信息
            print(f"  input图像形状: {input_image.shape}, 数据类型: {input_image.dtype}")
            print(f"  output图像形状: {output_image.shape}, 数据类型: {output_image.dtype}")
            
            # 调整维度顺序 - 确保是HWC格式 (高度, 宽度, 通道)
            if len(input_image.shape) == 3:
                if input_image.shape[2] == 3:
                    # HWC格式，已经是3通道
                    pass
                elif input_image.shape[0] == 3:
                    # CHW格式，需要转换为HWC
                    print(f"  调整维度顺序: CHW -> HWC")
                    input_image = np.transpose(input_image, (1, 2, 0))
                    output_image = np.transpose(output_image, (1, 2, 0))
            
            # 确保是3通道图像
            if len(input_image.shape) != 3 or input_image.shape[2] != 3:
                print(f"  警告: 图像不是3通道，形状为 {input_image.shape}")
                # 如果是灰度图像，转换为3通道
                if len(input_image.shape) == 2:
                    print(f"  将灰度图像转换为3通道")
                    input_image = np.stack([input_image, input_image, input_image], axis=2)
                    output_image = np.stack([output_image, output_image, output_image], axis=2)
                else:
                    print(f"  跳过非3通道图像")
                    continue
            
            # 归一化到0-1范围 (假设图像数据是0-255的uint8)
            if input_image.dtype == np.uint8:
                input_image = input_image.astype(np.float32) / 255.0
                output_image = output_image.astype(np.float32) / 255.0
            else:
                # 如果不是uint8，使用最大值归一化
                input_max = input_image.max()
                output_max = output_image.max()
                if input_max > 0:
                    input_image = input_image.astype(np.float32) / input_max
                if output_max > 0:
                    output_image = output_image.astype(np.float32) / output_max
            
            # 将数据加载为类
            item = TrainingData(input_image, output_image)
            # data数组保存所有的数据类
            datas.append(item)

            if load_count % 20 == 0:
                print('data was dumped now')
                training_datas_cross = cross_split(datas, 1)
                for index, cross_data in enumerate(training_datas_cross):
                    record_dir_item = record_dir + str(j) + '.pkl'
                    print('the ', j + 1, ' of', len(training_datas_cross), ' training datas is', len(cross_data))
                    data_dump(cross_data, record_dir_item)
                print('dump over')
                j = j + 1
                datas = []
                gc.collect()  # Explicitly call garbage collector
            elif load_count == len(self.spec_names):
                print('data was dumped now')
                training_datas_cross = cross_split(datas, 1)
                for index, cross_data in enumerate(training_datas_cross):
                    record_dir_item = record_dir + str(j) + '.pkl'
                    print('the ', j + 1, ' of', len(training_datas_cross), ' training datas is', len(cross_data))
                    data_dump(cross_data, record_dir_item)
                print('dump over')
                datas = []
                gc.collect()  # Explicitly call garbage collector
    
    def _load_mat_v7_3(self, file_path):
        """读取MATLAB v7.3格式的.mat文件"""
        data = {}
        with h5py.File(file_path, 'r') as f:
            for key in f.keys():
                # 获取数据
                dataset = f[key]
                
                # 如果是数据集
                if isinstance(dataset, h5py.Dataset):
                    # 读取数据
                    value = dataset[:]
                    
                    # 注意：h5py读取的数据维度可能是倒置的，需要调整
                    # MATLAB存储是列优先，而numpy是行优先
                    # 对于图像数据，我们可能需要转置
                    if len(value.shape) >= 2:
                        # 对于2D或更高维数据，反转所有维度
                        value = np.transpose(value)
                    
                    data[key] = value
                # 如果是组，递归处理
                elif isinstance(dataset, h5py.Group):
                    # 这里简单处理，只读取第一层
                    for subkey in dataset.keys():
                        if isinstance(dataset[subkey], h5py.Dataset):
                            subvalue = dataset[subkey][:]
                            if len(subvalue.shape) >= 2:
                                subvalue = np.transpose(subvalue)
                            data[subkey] = subvalue
        
        return data


# 数据打乱和划分
def cross_split(datas, slice_nums):
    datas_cross = [[] for index in range(slice_nums)]
    random.shuffle(datas)
    number = math.ceil(len(datas) / slice_nums)
    for i in range(slice_nums):
        print('\n we are spliting ', i, ' datas')
        start = i * number
        end = min(start + number, len(datas))
        for j in range(start, end):
            datas_cross[i].append(datas[j])
            print('the ', j)

    return datas_cross


def data_dump(datas_cross, record_dir):
    with open(record_dir, 'wb') as file_object:
        pickle.dump(datas_cross, file_object, protocol=-1)


def train_make(project_root='/home/data4/FSA/kuaisu_4um12'):
    spec_dir = os.path.join(project_root, 'data_input', 'train_matdata')
    record_dir = os.path.join(project_root, 'data_input', 'train_pkldata', 'train_pkldata')
    
    # 确保目录存在
    os.makedirs(spec_dir, exist_ok=True)
    os.makedirs(os.path.dirname(record_dir), exist_ok=True)
    
    training_datas = []
    spectral_data = SpectralData(spec_dir)
    spectral_data.load(training_datas, record_dir)


def test_make(project_root='/home/data4/FSA/kuaisu_4um12'):
    spec_dir = os.path.join(project_root, 'data_input', 'test_data')
    record_dir = os.path.join(project_root, 'data_input', 'test_pkldata', 'test_pkldata')
    
    # 确保目录存在
    os.makedirs(spec_dir, exist_ok=True)
    os.makedirs(os.path.dirname(record_dir), exist_ok=True)
    
    test_datas = []
    spectral_data = SpectralData(spec_dir)
    spectral_data.load(test_datas, record_dir)



if __name__ == '__main__':
    print('程序开始执行！')
    
    # 安装必要的包
    try:
        import h5py
    except ImportError:
        print("请先安装h5py包: pip install h5py")
        sys.exit(1)
    
    # 选择要运行的功能
    print("请选择要执行的操作:")
    print("1. 生成训练数据")
    print("2. 生成测试数据")
    print("3. 两者都生成")
    
    choice = input("请输入选择 (1/2/3): ").strip()
    
    if choice == '1':
        train_make()
    elif choice == '2':
        test_make()
    elif choice == '3':
        train_make()
        test_make()
    else:
        print("无效选择，默认生成训练数据")
        train_make()
    
    print('程序执行结束')
