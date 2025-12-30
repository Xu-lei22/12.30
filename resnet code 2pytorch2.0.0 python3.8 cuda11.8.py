import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import SimpleITK as sitk
from typing import List, Tuple, Optional, Callable
import re

class MedicalImageDataset(Dataset):
    """
    医学图像数据集类，用于加载 .nrrd 格式的图像和标签文件
    """
    
    def __init__(self, 
                 root_dir: str, 
                 image_pattern: str = "*_image.nrrd",
                 label_pattern: str = "*_label.nrrd",
                 transform: Optional[Callable] = None,
                 target_transform: Optional[Callable] = None):
        """
        初始化数据集
        
        Args:
            root_dir: 根目录路径（文件夹A的路径）
            image_pattern: 图像文件的匹配模式
            label_pattern: 标签文件的匹配模式
            transform: 图像数据的变换函数
            target_transform: 标签数据的变换函数
        """
        self.root_dir = root_dir
        self.image_pattern = image_pattern
        self.label_pattern = label_pattern
        self.transform = transform
        self.target_transform = target_transform
        
        # 获取所有数据对
        self.data_pairs = self._get_data_pairs()
        
        print(f"找到 {len(self.data_pairs)} 个数据对")
    
    def _get_data_pairs(self) -> List[Tuple[str, str]]:
        """
        获取所有图像和标签文件对
        
        Returns:
            包含(image_path, label_path)元组的列表
        """
        data_pairs = []
        
        # 遍历根目录下的所有子文件夹
        for subject_dir in os.listdir(self.root_dir):
            subject_path = os.path.join(self.root_dir, subject_dir)
            
            if not os.path.isdir(subject_path):
                continue
            
            # 在每个被试文件夹中查找图像和标签文件
            image_files = glob.glob(os.path.join(subject_path, self.image_pattern))
            label_files = glob.glob(os.path.join(subject_path, self.label_pattern))
            
            # 配对图像和标签文件
            for image_file in image_files:
                # 提取基础名称（去掉_image.nrrd部分）
                base_name = self._extract_base_name(image_file, "_image.nrrd")
                
                # 查找对应的标签文件
                corresponding_label = None
                for label_file in label_files:
                    label_base_name = self._extract_base_name(label_file, "_label.nrrd")
                    if base_name == label_base_name:
                        corresponding_label = label_file
                        break
                
                if corresponding_label:
                    data_pairs.append((image_file, corresponding_label))
                else:
                    print(f"警告: 未找到 {image_file} 对应的标签文件")
        
        return data_pairs
    
    def _extract_base_name(self, file_path: str, suffix: str) -> str:
        """
        从文件路径中提取基础名称
        
        Args:
            file_path: 完整文件路径
            suffix: 要移除的后缀
            
        Returns:
            基础名称
        """
        base_name = os.path.basename(file_path)
        if base_name.endswith(suffix):
            return base_name[:-len(suffix)]
        return base_name
    
    def __len__(self) -> int:
        return len(self.data_pairs)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        获取指定索引的数据项
        
        Args:
            idx: 数据索引
            
        Returns:
            (image, label) 张量对
        """
        image_path, label_path = self.data_pairs[idx]
        
        # 读取图像和标签
        image = self._load_nrrd(image_path)
        label = self._load_nrrd(label_path)
        
        # 应用变换
        if self.transform:
            image = self.transform(image)
        
        if self.target_transform:
            label = self.target_transform(label)
        
        return image, label
    
    def _load_nrrd(self, file_path: str) -> torch.Tensor:
        """
        加载 .nrrd 文件并转换为 PyTorch 张量
        
        Args:
            file_path: 文件路径
            
        Returns:
            PyTorch 张量
        """
        try:
            # 使用 SimpleITK 读取 .nrrd 文件
            image = sitk.ReadImage(file_path)
            # 转换为 numpy 数组
            image_array = sitk.GetArrayFromImage(image)
            
            # 处理不同的数据类型
            if image_array.dtype == np.uint16:
                # uint16 需要转换为 float32
                image_array = image_array.astype(np.float32)
            elif image_array.dtype == np.uint32:
                # uint32 需要转换为 float32
                image_array = image_array.astype(np.float32)
            elif image_array.dtype == np.uint64:
                # uint64 需要转换为 float32
                image_array = image_array.astype(np.float32)
            elif image_array.dtype not in [np.float32, np.float64, np.int8, np.int16, np.int32, np.int64, np.uint8, bool]:
                # 其他不支持的类型都转换为 float32
                image_array = image_array.astype(np.float32)
            
            # 转换为 PyTorch 张量
            image_tensor = torch.from_numpy(image_array).float()
            
            # 如果是 3D 图像，添加通道维度 (C, D, H, W)
            if len(image_tensor.shape) == 3:
                image_tensor = image_tensor.unsqueeze(0)
            
            return image_tensor
        
        except Exception as e:
            print(f"加载文件 {file_path} 时出错: {e}")
            raise
    
    def get_subject_info(self, idx: int) -> dict:
        """
        获取指定索引的被试信息
        
        Args:
            idx: 数据索引
            
        Returns:
            包含被试信息的字典
        """
        image_path, label_path = self.data_pairs[idx]
        
        return {
            'image_path': image_path,
            'label_path': label_path,
            'subject_dir': os.path.dirname(image_path),
            'subject_name': os.path.basename(os.path.dirname(image_path))
        }


def create_dataloader(root_dir: str,
                     batch_size: int = 1,
                     shuffle: bool = True,
                     num_workers: int = 4,
                     image_pattern: str = "*_image.nrrd",
                     label_pattern: str = "*_label.nrrd",
                     transform: Optional[Callable] = None,
                     target_transform: Optional[Callable] = None) -> DataLoader:
    """
    创建数据加载器
    
    Args:
        root_dir: 根目录路径
        batch_size: 批次大小
        shuffle: 是否打乱数据
        num_workers: 工作进程数
        image_pattern: 图像文件匹配模式
        label_pattern: 标签文件匹配模式
        transform: 图像变换函数
        target_transform: 标签变换函数
        
    Returns:
        DataLoader 对象
    """
    dataset = MedicalImageDataset(
        root_dir=root_dir,
        image_pattern=image_pattern,
        label_pattern=label_pattern,
        transform=transform,
        target_transform=target_transform
    )
    
    dataloader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    
    return dataloader


# 数据预处理示例
class Normalize:
    """标准化变换"""
    def __init__(self, mean: float = 0.0, std: float = 1.0):
        self.mean = mean
        self.std = std
    
    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return (tensor - self.mean) / self.std


class ToRange:
    """将数据缩放到指定范围"""
    def __init__(self, min_val: float = 0.0, max_val: float = 1.0):
        self.min_val = min_val
        self.max_val = max_val
    
    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        tensor_min = tensor.min()
        tensor_max = tensor.max()
        
        if tensor_max > tensor_min:
            tensor = (tensor - tensor_min) / (tensor_max - tensor_min)
            tensor = tensor * (self.max_val - self.min_val) + self.min_val
        
        return tensor


# 使用示例
if __name__ == "__main__":
    # 设置数据路径
    data_root = "data/"  # 替换为你的实际路径
    
    # 定义数据变换
    image_transform = ToRange(0, 1)  # 将图像缩放到 [0, 1] 范围
    label_transform = None  # 标签通常不需要变换
    
    # 创建数据加载器
    train_loader = create_dataloader(
        root_dir=data_root,
        batch_size=2,
        shuffle=True,
        num_workers=4,
        image_pattern="*_image.nrrd",
        label_pattern="*_label.nrrd",
        transform=image_transform,
        target_transform=label_transform
    )
    
    # 测试数据加载
    print(f"数据集大小: {len(train_loader.dataset)}")
    
    for batch_idx, (images, labels) in enumerate(train_loader):
        print(f"批次 {batch_idx}:")
        print(f"  图像形状: {images.shape}")
        print(f"  标签形状: {labels.shape}")
        print(f"  图像数据类型: {images.dtype}")
        print(f"  标签数据类型: {labels.dtype}")
        
        # 只显示前几个批次作为示例
        if batch_idx >= 2:
            break
    
    # 获取单个样本的详细信息
    dataset = train_loader.dataset
    sample_info = dataset.get_subject_info(0)
    print(f"\n第一个样本信息:")
    for key, value in sample_info.items():
        print(f"  {key}: {value}")