import h5py  # 用于MATLAB v7.3格式
import scipy.io as sio  # 用于v7.2及以下格式
import numpy as np
import os
import sys
import traceback

def detect_mat_version(file_path):
    """
    检测MAT文件的版本
    
    返回:
        'v7.3' 或 'v7.2_or_earlier' 或 'unknown'
    """
    try:
        # 尝试用h5py打开，如果是v7.3格式应该能成功
        with h5py.File(file_path, 'r') as f:
            # 检查是否包含MATLAB特定的属性
            if 'MATLAB_empty' in f.attrs or any('#refs#' in key for key in f.keys()):
                return 'v7.3'
            else:
                # 可能是v7.3但格式不标准，先当作v7.3处理
                return 'v7.3'
    except (OSError, IOError):
        # 如果不是HDF5格式，尝试用scipy.io.loadmat
        try:
            # 先读取一小部分数据判断
            with open(file_path, 'rb') as f:
                # 读取MATLAB文件头
                header = f.read(128)
                # MATLAB文件头通常包含"MATLAB"字样
                if b'MATLAB' in header:
                    return 'v7.2_or_earlier'
        except:
            pass
    return 'unknown'

def load_mat_file(file_path):
    """
    自动检测并加载MAT文件（支持v7.3和v7.2及以下版本）
    
    返回:
        data: 包含数据的字典
        version: 检测到的版本
    """
    version = detect_mat_version(file_path)
    
    if version == 'v7.3':
        # 使用h5py读取v7.3格式
        return load_mat_v73(file_path), 'v7.3'
    elif version == 'v7.2_or_earlier':
        # 使用scipy.io.loadmat读取旧格式
        return sio.loadmat(file_path), 'v7.2_or_earlier'
    else:
        # 尝试两种方法
        try:
            return sio.loadmat(file_path), 'v7.2_or_earlier'
        except:
            try:
                return load_mat_v73(file_path), 'v7.3'
            except Exception as e:
                raise ValueError(f"无法读取MAT文件 {file_path}: {str(e)}")

def load_mat_v73(file_path):
    """
    使用h5py读取MATLAB v7.3格式文件
    """
    data = {}
    
    with h5py.File(file_path, 'r') as f:
        # 递归遍历HDF5文件中的所有数据集
        def traverse(name, obj):
            if isinstance(obj, h5py.Dataset):
                # 获取数据集
                dataset = obj[()]
                
                # 如果是引用类型，需要解析
                if isinstance(dataset, h5py.Reference):
                    try:
                        ref_obj = f[dataset]
                        data[name] = ref_obj[()]
                    except:
                        data[name] = dataset
                else:
                    data[name] = dataset
            elif isinstance(obj, h5py.Group):
                # 如果是组，递归遍历
                for key in obj.keys():
                    traverse(f"{name}/{key}" if name else key, obj[key])
        
        # 开始遍历
        for key in f.keys():
            traverse(key, f[key])
    
    return data

def read_mat_keys_basic(mat_file_path):
    """
    读取MAT文件并输出所有键名（支持v7.3格式）
    """
    try:
        # 检查文件是否存在
        if not os.path.exists(mat_file_path):
            print(f"错误：文件不存在 - {mat_file_path}")
            return
        
        print(f"正在读取MAT文件: {mat_file_path}")
        print("=" * 60)
        
        # 加载MAT文件
        data, version = load_mat_file(mat_file_path)
        
        print(f"文件格式: MATLAB {version}")
        print(f"文件大小: {os.path.getsize(mat_file_path):,} 字节")
        print("-" * 60)
        
        # 获取所有键名
        keys = list(data.keys())
        
        # 过滤掉MATLAB系统变量（通常以__开头或以#开头）
        user_keys = [key for key in keys if not (key.startswith('__') or key.startswith('#'))]
        system_keys = [key for key in keys if (key.startswith('__') or key.startswith('#'))]
        
        print(f"文件包含 {len(user_keys)} 个用户变量:")
        print("-" * 40)
        
        # 显示用户变量信息
        for i, key in enumerate(user_keys, 1):
            value = data[key]
            print(f"{i:3d}. {key}")
            print(f"     类型: {type(value).__name__}")
            
            if hasattr(value, 'shape'):
                print(f"     形状: {value.shape}")
            
            if hasattr(value, 'dtype'):
                print(f"     数据类型: {value.dtype}")
            
            if isinstance(value, np.ndarray):
                print(f"     元素数量: {value.size:,}")
                
                # 计算内存大小
                if hasattr(value, 'nbytes'):
                    mb_size = value.nbytes / (1024 * 1024)
                    print(f"     内存大小: {value.nbytes:,} 字节 ({mb_size:.2f} MB)")
                
                # 数值统计
                if np.issubdtype(value.dtype, np.number):
                    try:
                        if value.size > 0:
                            print(f"     数值范围: [{np.min(value):.2f}, {np.max(value):.2f}]")
                            print(f"     均值: {np.mean(value):.2f} ± {np.std(value):.2f}")
                    except:
                        pass
            
            print()
        
        # 显示系统变量（可选）
        if system_keys:
            print(f"系统变量 ({len(system_keys)} 个):")
            for key in system_keys:
                print(f"  - {key}")
        
        print("=" * 60)
        
    except Exception as e:
        print(f"读取文件时出错:")
        print(f"  错误类型: {type(e).__name__}")
        print(f"  错误信息: {str(e)}")
        print("\n详细错误信息:")
        traceback.print_exc()

def batch_read_mat_keys(folder_path):
    """
    批量读取文件夹中所有MAT文件的键名
    """
    try:
        # 检查文件夹是否存在
        if not os.path.exists(folder_path):
            print(f"错误：文件夹不存在 - {folder_path}")
            return
        
        # 获取所有MAT文件
        mat_files = [f for f in os.listdir(folder_path) if f.lower().endswith('.mat')]
        
        if not mat_files:
            print(f"未找到MAT文件: {folder_path}")
            return
        
        print(f"在文件夹中找到 {len(mat_files)} 个MAT文件: {folder_path}")
        print("=" * 60)
        
        # 统计所有文件中的变量
        all_keys_summary = {}
        format_stats = {'v7.3': 0, 'v7.2_or_earlier': 0, 'unknown': 0}
        
        for i, mat_file in enumerate(mat_files, 1):
            file_path = os.path.join(folder_path, mat_file)
            
            print(f"\n[{i}/{len(mat_files)}] 文件: {mat_file}")
            print("-" * 40)
            
            try:
                # 加载MAT文件
                data, version = load_mat_file(file_path)
                format_stats[version] = format_stats.get(version, 0) + 1
                
                # 获取用户键名
                user_keys = [key for key in data.keys() if not (key.startswith('__') or key.startswith('#'))]
                
                # 显示每个文件的键名
                for key in user_keys:
                    value = data[key]
                    
                    if hasattr(value, 'shape'):
                        key_info = f"形状: {value.shape}, 类型: {type(value).__name__}"
                    else:
                        key_info = f"类型: {type(value).__name__}"
                    
                    print(f"  {key} - {key_info}")
                    
                    # 更新统计信息
                    if key in all_keys_summary:
                        all_keys_summary[key]['count'] += 1
                        
                        # 记录形状信息
                        if hasattr(value, 'shape'):
                            shape_str = str(value.shape)
                            if shape_str not in all_keys_summary[key]['shapes']:
                                all_keys_summary[key]['shapes'].append(shape_str)
                    else:
                        all_keys_summary[key] = {
                            'count': 1,
                            'shapes': [str(value.shape)] if hasattr(value, 'shape') else [],
                            'dtype': str(value.dtype) if hasattr(value, 'dtype') else 'unknown'
                        }
                        
            except Exception as e:
                print(f"  错误: 无法读取文件 - {str(e)}")
        
        # 显示统计摘要
        print("\n" + "=" * 60)
        print("文件格式统计:")
        print("-" * 40)
        for fmt, count in format_stats.items():
            if count > 0:
                percentage = (count / len(mat_files)) * 100
                print(f"  {fmt}: {count} 个文件 ({percentage:.1f}%)")
        
        print("\n变量统计摘要:")
        print("-" * 40)
        
        # 按出现频率排序
        sorted_keys = sorted(all_keys_summary.items(), key=lambda x: x[1]['count'], reverse=True)
        
        for key, info in sorted_keys:
            print(f"{key}:")
            print(f"  出现次数: {info['count']}/{len(mat_files)} ({info['count']/len(mat_files)*100:.1f}%)")
            
            if info['shapes']:
                if len(info['shapes']) <= 3:
                    shapes_str = ', '.join(info['shapes'])
                    print(f"  形状: {shapes_str}")
                else:
                    print(f"  形状: {len(info['shapes'])} 种不同的形状")
                    # 显示最常见的前3种形状
                    from collections import Counter
                    shape_counter = Counter(info['shapes'])
                    common_shapes = shape_counter.most_common(3)
                    for shape, cnt in common_shapes:
                        print(f"    - {shape}: {cnt} 次")
            
            if info['dtype'] != 'unknown':
                print(f"  数据类型: {info['dtype']}")
            
            print()
        
        print("=" * 60)
        
    except Exception as e:
        print(f"处理文件夹时出错: {str(e)}")
        traceback.print_exc()

def save_keys_to_file(mat_file_path, output_file=None):
    """
    将MAT文件的键名保存到文本文件
    """
    try:
        if not os.path.exists(mat_file_path):
            print(f"错误：文件不存在 - {mat_file_path}")
            return
        
        if output_file is None:
            base_name = os.path.splitext(os.path.basename(mat_file_path))[0]
            output_file = f"{base_name}_keys.txt"
        
        data, version = load_mat_file(mat_file_path)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(f"MAT文件分析报告\n")
            f.write("=" * 60 + "\n")
            f.write(f"文件: {mat_file_path}\n")
            f.write(f"格式: MATLAB {version}\n")
            f.write(f"大小: {os.path.getsize(mat_file_path):,} 字节\n")
            f.write("=" * 60 + "\n\n")
            
            # 用户变量
            user_keys = [key for key in data.keys() if not (key.startswith('__') or key.startswith('#'))]
            f.write(f"用户变量 ({len(user_keys)} 个):\n")
            f.write("-" * 40 + "\n")
            
            for i, key in enumerate(user_keys, 1):
                value = data[key]
                f.write(f"{i:3d}. {key}\n")
                f.write(f"    类型: {type(value).__name__}\n")
                
                if hasattr(value, 'shape'):
                    f.write(f"    形状: {value.shape}\n")
                
                if hasattr(value, 'dtype'):
                    f.write(f"    数据类型: {value.dtype}\n")
                
                if isinstance(value, np.ndarray):
                    f.write(f"    元素数量: {value.size:,}\n")
                    
                    if hasattr(value, 'nbytes'):
                        mb_size = value.nbytes / (1024 * 1024)
                        f.write(f"    内存大小: {value.nbytes:,} 字节 ({mb_size:.2f} MB)\n")
                
                f.write("\n")
        
        print(f"键名已保存到: {output_file}")
        
    except Exception as e:
        print(f"保存文件时出错: {str(e)}")

if __name__ == "__main__":
    print("MAT文件键名查看器 (支持MATLAB v7.3格式)")
    print("=" * 60)
    print("1. 读取单个MAT文件")
    print("2. 批量读取文件夹中的MAT文件")
    print("3. 将键名保存到文本文件")
    print("=" * 60)
    
    try:
        choice = input("请选择操作 (1, 2 或 3): ").strip()
        
        if choice == "1":
            # 读取单个文件
            file_path = input("请输入MAT文件路径: ").strip()
            read_mat_keys_basic(file_path)
            
        elif choice == "2":
            # 批量读取文件
            folder_path = input("请输入文件夹路径: ").strip()
            batch_read_mat_keys(folder_path)
            
        elif choice == "3":
            # 保存键名到文件
            file_path = input("请输入MAT文件路径: ").strip()
            output_file = input("请输入输出文件名 (可选，直接回车使用默认名称): ").strip()
            if not output_file:
                output_file = None
            save_keys_to_file(file_path, output_file)
            
        else:
            print("无效选择")
            
    except KeyboardInterrupt:
        print("\n程序被用户中断")
    except Exception as e:
        print(f"程序执行出错: {str(e)}")
        traceback.print_exc()
