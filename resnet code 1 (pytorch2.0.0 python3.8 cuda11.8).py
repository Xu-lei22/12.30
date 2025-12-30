import os
import torch
import torch.nn as nn
import torchvision.models as models
import numpy as np
import pandas as pd  # 新增：用于CSV处理
from tqdm import tqdm
import pickle
from typing import Dict, List, Tuple
import json
from datetime import datetime

# 导入之前的 dataloader
from dataloader import create_dataloader, MedicalImageDataset

class ResNetFeatureExtractor:
    """
    ResNet特征提取器类
    """
    
    def __init__(self, model_name: str, input_channels: int = 1, pretrained: bool = True):
        """
        初始化ResNet特征提取器
        
        Args:
            model_name: 模型名称 ('resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152')
            input_channels: 输入通道数（医学图像通常为1）
            pretrained: 是否使用预训练权重
        """
        self.model_name = model_name
        self.input_channels = input_channels
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 创建模型
        self.model = self._create_model(pretrained)
        self.model.to(self.device)
        self.model.eval()
        
        print(f"初始化 {model_name} 特征提取器，设备: {self.device}")
    
    def _create_model(self, pretrained: bool) -> nn.Module:
        """
        创建ResNet模型并修改为特征提取器
        
        Args:
            pretrained: 是否使用预训练权重
            
        Returns:
            修改后的模型
        """
        # 根据模型名称创建相应的ResNet
        if self.model_name == 'resnet18':
            model = models.resnet18(pretrained=pretrained)
        elif self.model_name == 'resnet34':
            model = models.resnet34(pretrained=pretrained)
        elif self.model_name == 'resnet50':
            model = models.resnet50(pretrained=pretrained)
        elif self.model_name == 'resnet101':
            model = models.resnet101(pretrained=pretrained)
        elif self.model_name == 'resnet152':
            model = models.resnet152(pretrained=pretrained)
        else:
            raise ValueError(f"不支持的模型: {self.model_name}")
        
        # 修改输入层以适应医学图像的通道数
        if self.input_channels != 3:
            # 保存原始权重
            original_conv1 = model.conv1
            
            # 创建新的第一层卷积
            model.conv1 = nn.Conv2d(
                self.input_channels, 
                original_conv1.out_channels,
                kernel_size=original_conv1.kernel_size,
                stride=original_conv1.stride,
                padding=original_conv1.padding,
                bias=False
            )
            
            # 如果使用预训练权重且输入通道为1，复制RGB的平均值作为初始权重
            if pretrained and self.input_channels == 1:
                with torch.no_grad():
                    model.conv1.weight = nn.Parameter(
                        original_conv1.weight.mean(dim=1, keepdim=True)
                    )
        
        # 移除最后的分类层，保留特征提取部分
        feature_extractor = nn.Sequential(*list(model.children())[:-1])
        
        return feature_extractor
    
    def extract_features(self, dataloader) -> Tuple[np.ndarray, List[str]]:
        """
        从数据加载器中提取特征
        
        Args:
            dataloader: 数据加载器
            
        Returns:
            特征数组和对应的文件路径列表
        """
        features_list = []
        file_paths = []
        
        print(f"开始使用 {self.model_name} 提取特征...")
        
        with torch.no_grad():
            for batch_idx, (images, labels) in enumerate(tqdm(dataloader, desc=f"提取特征 ({self.model_name})")):
                # 处理3D医学图像数据
                batch_features = []
                
                for i in range(images.shape[0]):  # 遍历批次中的每个样本
                    image = images[i]  # shape: (C, D, H, W) 或 (C, H, W)
                    
                    # 如果是3D图像，需要处理每个切片或选择中间切片
                    if len(image.shape) == 4:  # (C, D, H, W)
                        # 选择中间切片作为代表
                        middle_slice_idx = image.shape[1] // 2
                        image_2d = image[:, middle_slice_idx, :, :]  # (C, H, W)
                    else:  # (C, H, W)
                        image_2d = image
                    
                    # 确保图像大小适合ResNet（至少224x224）
                    if image_2d.shape[-1] < 224 or image_2d.shape[-2] < 224:
                        # 使用插值调整大小
                        image_2d = torch.nn.functional.interpolate(
                            image_2d.unsqueeze(0), 
                            size=(224, 224), 
                            mode='bilinear', 
                            align_corners=False
                        ).squeeze(0)
                    
                    # 添加批次维度并移到设备
                    image_2d = image_2d.unsqueeze(0).to(self.device)
                    
                    # 提取特征
                    features = self.model(image_2d)
                    features = features.view(features.size(0), -1)  # 展平
                    batch_features.append(features.cpu().numpy())
                    
                    # 获取文件路径信息
                    dataset = dataloader.dataset
                    actual_idx = batch_idx * dataloader.batch_size + i
                    if actual_idx < len(dataset):
                        subject_info = dataset.get_subject_info(actual_idx)
                        file_paths.append(subject_info['image_path'])
                
                # 将批次特征添加到列表
                if batch_features:
                    features_list.extend(batch_features)
        
        # 转换为numpy数组
        features_array = np.vstack(features_list)
        
        print(f"{self.model_name} 特征提取完成，特征形状: {features_array.shape}")
        
        return features_array, file_paths


class FeatureExtractionPipeline:
    """
    特征提取流水线
    """
    
    def __init__(self, data_root: str, output_dir: str = "extracted_features"):
        """
        初始化特征提取流水线
        
        Args:
            data_root: 数据根目录
            output_dir: 特征保存目录
        """
        self.data_root = data_root
        self.output_dir = output_dir
        self.model_names = ['resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152']
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 创建数据加载器
        self.dataloader = self._create_dataloader()
    
    def _create_dataloader(self):
        """
        创建数据加载器
        """
        # 简单的数据变换（标准化到0-1范围）
        from dataloader import ToRange
        transform = ToRange(0, 1)
        
        dataloader = create_dataloader(
            root_dir=self.data_root,
            batch_size=1,  # 使用batch_size=1以便更好地处理3D数据
            shuffle=False,  # 保持顺序以便对应文件路径
            num_workers=0,  # 设置为0避免多进程问题
            transform=transform
        )
        
        return dataloader
    
    def extract_all_features(self):
        """
        使用所有ResNet模型提取特征
        """
        results = {}
        
        for model_name in self.model_names:
            print(f"\n{'='*50}")
            print(f"开始处理 {model_name.upper()}")
            print(f"{'='*50}")
            
            try:
                # 创建特征提取器
                extractor = ResNetFeatureExtractor(model_name, input_channels=1)
                
                # 提取特征
                features, file_paths = extractor.extract_features(self.dataloader)
                
                # 保存特征
                self._save_features(model_name, features, file_paths)
                
                # 记录结果
                results[model_name] = {
                    'feature_shape': features.shape,
                    'num_samples': len(file_paths),
                    'status': 'success'
                }
                
                print(f"{model_name} 处理完成")
                
                # 清理GPU内存
                del extractor
                torch.cuda.empty_cache()
                
            except Exception as e:
                print(f"{model_name} 处理失败: {e}")
                results[model_name] = {
                    'status': 'failed',
                    'error': str(e)
                }
        
        # 保存处理结果摘要
        self._save_summary(results)
        
        return results
    
    def _save_features(self, model_name: str, features: np.ndarray, file_paths: List[str]):
        """
        保存特征到文件（支持多种格式：npy, csv, json, pkl）
        
        Args:
            model_name: 模型名称
            features: 特征数组
            file_paths: 文件路径列表
        """
        # 创建模型特定的输出目录
        model_output_dir = os.path.join(self.output_dir, model_name)
        os.makedirs(model_output_dir, exist_ok=True)
        
        # 1. 保存特征数组（NPY格式）
        features_npy_path = os.path.join(model_output_dir, f"{model_name}_features.npy")
        np.save(features_npy_path, features)
        print(f"  NPY特征已保存到: {features_npy_path}")
        
        # 2. 保存特征数组（CSV格式）
        features_csv_path = os.path.join(model_output_dir, f"{model_name}_features.csv")
        
        # 创建特征DataFrame，列名为feature_0, feature_1, ...
        feature_columns = [f"feature_{i}" for i in range(features.shape[1])]
        features_df = pd.DataFrame(features, columns=feature_columns)
        
        # 添加文件路径列作为第一列
        features_df.insert(0, 'file_path', file_paths)
        
        # 保存为CSV
        features_df.to_csv(features_csv_path, index=False, encoding='utf-8')
        print(f"  CSV特征已保存到: {features_csv_path}")
        
        # 3. 保存文件信息（CSV格式）
        file_info_csv_path = os.path.join(model_output_dir, f"{model_name}_file_info.csv")
        
        file_info_df = pd.DataFrame({
            'sample_id': range(len(file_paths)),
            'file_path': file_paths,
            'feature_dim': [features.shape[1]] * len(file_paths),
            'model_name': [model_name] * len(file_paths),
            'extraction_time': [datetime.now().isoformat()] * len(file_paths)
        })
        
        file_info_df.to_csv(file_info_csv_path, index=False, encoding='utf-8')
        print(f"  CSV文件信息已保存到: {file_info_csv_path}")
        
        # 4. 保存文件路径信息（JSON格式）
        paths_info = {
            'file_paths': file_paths,
            'feature_shape': features.shape,
            'extraction_time': datetime.now().isoformat(),
            'model_name': model_name
        }
        
        paths_json_path = os.path.join(model_output_dir, f"{model_name}_file_info.json")
        with open(paths_json_path, 'w', encoding='utf-8') as f:
            json.dump(paths_info, f, indent=2, ensure_ascii=False)
        print(f"  JSON文件信息已保存到: {paths_json_path}")
        
        # 5. 保存完整数据（PKL格式）
        data_dict = {
            'features': features,
            'file_paths': file_paths,
            'model_name': model_name,
            'extraction_time': datetime.now().isoformat()
        }
        
        pickle_path = os.path.join(model_output_dir, f"{model_name}_complete_data.pkl")
        with open(pickle_path, 'wb') as f:
            pickle.dump(data_dict, f)
        print(f"  PKL完整数据已保存到: {pickle_path}")
        
        # 6. 创建数据摘要（CSV格式）
        summary_csv_path = os.path.join(model_output_dir, f"{model_name}_summary.csv")
        
        summary_df = pd.DataFrame({
            'metric': [
                'num_samples', 
                'feature_dimensions', 
                'total_features', 
                'model_name',
                'extraction_time'
            ],
            'value': [
                len(file_paths),
                features.shape[1],
                features.shape[0] * features.shape[1],
                model_name,
                datetime.now().isoformat()
            ]
        })
        
        summary_df.to_csv(summary_csv_path, index=False, encoding='utf-8')
        print(f"  CSV数据摘要已保存到: {summary_csv_path}")
    
    def _save_summary(self, results: Dict):
        """
        保存处理结果摘要
        
        Args:
            results: 处理结果字典
        """
        # JSON格式摘要
        summary_json_path = os.path.join(self.output_dir, "extraction_summary.json")
        
        summary = {
            'extraction_time': datetime.now().isoformat(),
            'data_root': self.data_root,
            'output_dir': self.output_dir,
            'total_models': len(self.model_names),
            'results': results
        }
        
        with open(summary_json_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        print(f"\nJSON处理摘要已保存到: {summary_json_path}")
        
        # CSV格式摘要
        summary_csv_path = os.path.join(self.output_dir, "extraction_summary.csv")
        
        summary_rows = []
        for model_name, result in results.items():
            if result['status'] == 'success':
                summary_rows.append({
                    'model_name': model_name,
                    'status': result['status'],
                    'num_samples': result['num_samples'],
                    'feature_height': result['feature_shape'][0],
                    'feature_width': result['feature_shape'][1],
                    'extraction_time': datetime.now().isoformat(),
                    'error_message': None
                })
            else:
                summary_rows.append({
                    'model_name': model_name,
                    'status': result['status'],
                    'num_samples': None,
                    'feature_height': None,
                    'feature_width': None,
                    'extraction_time': datetime.now().isoformat(),
                    'error_message': result.get('error', '未知错误')
                })
        
        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_csv(summary_csv_path, index=False, encoding='utf-8')
        
        print(f"CSV处理摘要已保存到: {summary_csv_path}")


def load_extracted_features(model_name: str, output_dir: str = "extracted_features", format_type: str = "pkl"):
    """
    加载已提取的特征
    
    Args:
        model_name: 模型名称
        output_dir: 特征保存目录
        format_type: 加载格式 ('pkl', 'csv', 'npy')
        
    Returns:
        包含特征和文件路径的字典或DataFrame
    """
    if format_type == "pkl":
        pickle_path = os.path.join(output_dir, model_name, f"{model_name}_complete_data.pkl")
        
        if not os.path.exists(pickle_path):
            raise FileNotFoundError(f"未找到特征文件: {pickle_path}")
        
        with open(pickle_path, 'rb') as f:
            data = pickle.load(f)
        
        return data
    
    elif format_type == "csv":
        csv_path = os.path.join(output_dir, model_name, f"{model_name}_features.csv")
        
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"未找到CSV特征文件: {csv_path}")
        
        # 读取CSV文件
        features_df = pd.read_csv(csv_path, encoding='utf-8')
        
        return {
            'features_df': features_df,
            'file_paths': features_df['file_path'].tolist(),
            'features': features_df.drop('file_path', axis=1).values,
            'model_name': model_name
        }
    
    elif format_type == "npy":
        npy_path = os.path.join(output_dir, model_name, f"{model_name}_features.npy")
        json_path = os.path.join(output_dir, model_name, f"{model_name}_file_info.json")
        
        if not os.path.exists(npy_path):
            raise FileNotFoundError(f"未找到NPY特征文件: {npy_path}")
        
        features = np.load(npy_path)
        
        if os.path.exists(json_path):
            with open(json_path, 'r', encoding='utf-8') as f:
                file_info = json.load(f)
            file_paths = file_info.get('file_paths', [])
        else:
            file_paths = []
        
        return {
            'features': features,
            'file_paths': file_paths,
            'model_name': model_name
        }
    
    else:
        raise ValueError(f"不支持的格式类型: {format_type}. 支持的格式: 'pkl', 'csv', 'npy'")


# 使用示例
if __name__ == "__main__":
    # 设置数据路径
    data_root = "data"  # 替换为你的实际数据路径
    output_dir = "extracted_features"
    
    # 创建特征提取流水线
    pipeline = FeatureExtractionPipeline(data_root, output_dir)
    
    # 提取所有模型的特征
    results = pipeline.extract_all_features()
    
    # 打印结果摘要
    print(f"\n{'='*60}")
    print("特征提取结果摘要")
    print(f"{'='*60}")
    
    for model_name, result in results.items():
        if result['status'] == 'success':
            print(f"{model_name:12}: ✅ 成功 - 特征形状 {result['feature_shape']}")
        else:
            print(f"{model_name:12}: ❌ 失败 - {result.get('error', '未知错误')}")
    
    print(f"\n所有特征已保存到: {output_dir}")
    print("保存格式包括: NPY, CSV, JSON, PKL")
    
    # 演示如何加载特征（不同格式）
    print(f"\n{'='*60}")
    print("特征加载示例")
    print(f"{'='*60}")
    
    try:
        # 加载PKL格式的ResNet18特征
        resnet18_pkl = load_extracted_features('resnet18', output_dir, format_type='pkl')
        print(f"PKL格式 - ResNet18 特征形状: {resnet18_pkl['features'].shape}")
        
        # 加载CSV格式的ResNet18特征
        resnet18_csv = load_extracted_features('resnet18', output_dir, format_type='csv')
        print(f"CSV格式 - ResNet18 特征形状: {resnet18_csv['features'].shape}")
        print(f"CSV DataFrame 形状: {resnet18_csv['features_df'].shape}")
        
        # 加载NPY格式的ResNet18特征
        resnet18_npy = load_extracted_features('resnet18', output_dir, format_type='npy')
        print(f"NPY格式 - ResNet18 特征形状: {resnet18_npy['features'].shape}")
        
        print(f"文件数量: {len(resnet18_pkl['file_paths'])}")
        print(f"第一个文件: {resnet18_pkl['file_paths'][0] if resnet18_pkl['file_paths'] else 'None'}")
        
    except Exception as e:
        print(f"加载特征时出错: {e}")