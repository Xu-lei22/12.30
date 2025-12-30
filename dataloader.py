import os
import numpy as np
import nrrd
import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from torch.nn.functional import interpolate

class ResizeTransform:
    """将图像调整到指定尺寸的转换类"""
    
    def __init__(self, output_size):
        """
        参数:
            output_size (tuple): 目标尺寸 (深度, 高度, 宽度)
        """
        self.output_size = output_size
    
    def __call__(self, sample):
        image, label = sample['image'], sample['label']
        
        # 调整维度顺序以适应PyTorch的格式 (C, D, H, W)
        # 假设输入是 (D, H, W)，添加通道维度
        image = image[np.newaxis, ...]  # 变为 (1, D, H, W)
        
        # 转换为张量
        image_tensor = torch.from_numpy(image).float()
        
        # 调整大小
        # 使用三线性插值调整图像
        resized_image = interpolate(
            image_tensor.unsqueeze(0),  # 添加批次维度
            size=self.output_size,
            mode='trilinear',
            align_corners=False
        ).squeeze(0)  # 移除批次维度
        
        # 移除通道维度
        resized_image = resized_image.squeeze(0)
        
        return {
            'image': resized_image,
            'label': torch.tensor(label, dtype=torch.long),  # 标签转为tensor
            'image_path': sample['image_path'],
            'subject_id': sample['subject_id'],
            'subject_name': sample['subject_name'],
            'original_shape': image.shape[1:],  # 原始尺寸 (D, H, W)
            'image_header': sample['image_header']
        }

class MedicalImageDataset(Dataset):
    """医学影像数据集加载器，用于加载NRRD格式的图像和Excel中的标签数据"""
    
    def __init__(self, data_dir, label_excel_path, transform=None):
        """
        初始化数据集
        
        参数:
            data_dir (str): 数据根目录路径，包含所有被试文件夹
            label_excel_path (str): 标签Excel文件路径
            transform (callable, 可选): 应用于样本的转换函数
        """
        self.data_dir = data_dir
        self.transform = transform
        
        # 读取Excel文件中的标签信息
        try:
            # 读取Excel文件，假设第一列是ID，第二列是姓名，第三列是标签
            self.label_df = pd.read_excel(label_excel_path, header=0)
            
            # 假设列名为：第一列ID，第二列姓名，第三列标签
            # 如果列名不同，请相应修改
            if len(self.label_df.columns) >= 3:
                self.label_df.columns = ['ID', '姓名', '标签']
            else:
                raise ValueError("Excel文件应该包含至少3列：ID、姓名、标签")
                
            # 将ID转换为字符串，以便与文件夹名称匹配
            self.label_df['ID'] = self.label_df['ID'].astype(str)
            
            print(f"成功读取标签文件，共有 {len(self.label_df)} 个样本")
            print("标签分布：")
            print(self.label_df['标签'].value_counts())
            
        except Exception as e:
            raise ValueError(f"无法读取Excel文件 {label_excel_path}: {e}")
        
        # 获取所有被试文件夹
        self.subject_folders = [
            f for f in os.listdir(data_dir) 
            if os.path.isdir(os.path.join(data_dir, f))
        ]
        
        # 验证每个被试文件夹是否包含图像文件，并且在Excel中有对应标签
        self.valid_subjects = []
        missing_labels = []
        missing_images = []
        
        for subj_id in self.subject_folders:
            subj_dir = os.path.join(data_dir, subj_id)
            image_path = os.path.join(subj_dir, f"{subj_id}_image.nrrd")
            
            # 检查图像文件是否存在
            if not os.path.exists(image_path):
                missing_images.append(subj_id)
                continue
            
            # 检查Excel中是否有对应的标签
            label_row = self.label_df[self.label_df['ID'] == subj_id]
            if label_row.empty:
                missing_labels.append(subj_id)
                continue
            
            # 获取标签和姓名
            label = label_row.iloc[0]['标签']
            name = label_row.iloc[0]['姓名']
            
            self.valid_subjects.append({
                'id': subj_id,
                'image_path': image_path,
                'label': label,
                'name': name
            })
        
        # 报告缺失的数据
        if missing_images:
            print(f"警告: 以下ID缺少图像文件: {missing_images}")
        if missing_labels:
            print(f"警告: 以下ID在Excel文件中未找到标签: {missing_labels}")
        
        print(f"有效样本数量: {len(self.valid_subjects)}")
        
        # 按ID排序
        self.valid_subjects.sort(key=lambda x: int(x['id']) if x['id'].isdigit() else float('inf'))
    
    def __len__(self):
        """返回数据集中的样本数量"""
        return len(self.valid_subjects)
    
    def __getitem__(self, idx):
        """根据索引获取样本"""
        if torch.is_tensor(idx):
            idx = idx.tolist()
            
        # 获取样本信息
        subject_info = self.valid_subjects[idx]
        image_path = subject_info['image_path']
        label = subject_info['label']
        subject_id = subject_info['id']
        subject_name = subject_info['name']
        
        # 读取NRRD图像文件
        try:
            image_data, image_header = nrrd.read(image_path)
        except Exception as e:
            raise ValueError(f"无法读取图像文件 {image_path}: {e}")
        
        # 将数据转换为numpy数组并确保类型正确
        image = np.array(image_data, dtype=np.float32)
        
        # 创建样本字典
        sample = {
            'image': image,
            'label': label,
            'image_path': image_path,
            'subject_id': subject_id,
            'subject_name': subject_name,
            'image_header': image_header
        }
        
        # 应用转换（如果有）
        if self.transform:
            sample = self.transform(sample)
            
        return sample
    
    def get_label_distribution(self):
        """获取标签分布信息"""
        labels = [subject['label'] for subject in self.valid_subjects]
        unique, counts = np.unique(labels, return_counts=True)
        return dict(zip(unique, counts))
    
    def get_subject_info(self, idx):
        """获取指定索引的被试信息"""
        if idx < len(self.valid_subjects):
            return self.valid_subjects[idx]
        else:
            raise IndexError(f"索引 {idx} 超出范围")

def get_dataloader(data_dir, label_excel_path, target_size, batch_size=1, shuffle=True, num_workers=0):
    """
    创建并返回DataLoader实例
    
    参数:
        data_dir (str): 数据根目录
        label_excel_path (str): 标签Excel文件路径
        target_size (tuple): 目标尺寸 (深度, 高度, 宽度)
        batch_size (int): 批处理大小
        shuffle (bool): 是否打乱数据顺序
        num_workers (int): 加载数据的进程数
        
    返回:
        DataLoader: 数据加载器实例
        Dataset: 数据集实例（用于获取额外信息）
    """
    # 创建转换实例，将所有数据调整到目标尺寸
    transform = ResizeTransform(target_size)
    
    dataset = MedicalImageDataset(data_dir, label_excel_path, transform=transform)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers
    )
    return dataloader, dataset

# 使用示例
if __name__ == "__main__":
    # 数据目录路径和Excel文件路径（根据实际情况修改）
    data_directory = "./data"
    excel_file_path = "./label.xlsx"  # Excel文件路径
    
    # 设置目标尺寸
    target_size = (64, 512, 512)  # (深度, 高度, 宽度)
    
    # 创建数据加载器
    try:
        dataloader, dataset = get_dataloader(
            data_dir=data_directory,
            label_excel_path=excel_file_path,
            target_size=target_size,
            batch_size=2,
            shuffle=True,
            num_workers=2
        )
        
        # 显示数据集信息
        print("\n=== 数据集信息 ===")
        print(f"总样本数: {len(dataset)}")
        print(f"标签分布: {dataset.get_label_distribution()}")
        
        # 测试数据加载
        print("\n=== 测试数据加载 ===")
        for i, batch in enumerate(dataloader):
            print(f"\n批次 {i+1}")
            print(f"图像形状: {batch['image'].shape}")
            print(f"标签: {batch['label']}")
            print(f"被试ID: {batch['subject_id']}")
            print(f"被试姓名: {batch['subject_name']}")
            
            # 只显示前2个批次的信息
            if i == 1:
                break
                
        # 显示几个样本的详细信息
        print("\n=== 样本详细信息 ===")
        for i in range(min(5, len(dataset))):
            info = dataset.get_subject_info(i)
            print(f"样本 {i+1}: ID={info['id']}, 姓名={info['name']}, 标签={info['label']}")
            
    except Exception as e:
        print(f"错误: {e}")
        print("请检查数据目录和Excel文件路径是否正确")