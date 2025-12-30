import os
import numpy as np
import nrrd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import pandas as pd
import math
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import random

# ==================== 数据增强部分 ====================

class DataAugmentation3D:
    """3D医学图像数据增强"""
    
    def __init__(self, 
                 flip_prob=0.5,
                 rotate_prob=0.5,
                 noise_prob=0.3,
                 brightness_prob=0.3):
        self.flip_prob = flip_prob
        self.rotate_prob = rotate_prob
        self.noise_prob = noise_prob
        self.brightness_prob = brightness_prob
    
    def __call__(self, image):
        """应用随机增强"""
        # 随机左右翻转
        if random.random() < self.flip_prob:
            image = torch.flip(image, dims=[2])
        
        # 随机上下翻转
        if random.random() < self.flip_prob:
            image = torch.flip(image, dims=[1])
        
        # 随机前后翻转
        if random.random() < self.flip_prob:
            image = torch.flip(image, dims=[0])
        
        # 随机旋转（90度的倍数）
        if random.random() < self.rotate_prob:
            k = random.randint(1, 3)
            image = torch.rot90(image, k, dims=[1, 2])
        
        # 添加高斯噪声
        if random.random() < self.noise_prob:
            noise = torch.randn_like(image) * 0.02
            image = image + noise
        
        # 亮度调整
        if random.random() < self.brightness_prob:
            brightness_factor = random.uniform(0.9, 1.1)
            image = image * brightness_factor
        
        # 裁剪到合理范围
        image = torch.clamp(image, 0, 1)
        
        return image

class ResizeTransform:
    """将图像调整到指定尺寸的转换类"""
    
    def __init__(self, output_size, augment=False):
        self.output_size = output_size
        self.augment = augment
        if augment:
            self.augmentation = DataAugmentation3D()
    
    def __call__(self, sample):
        image, label = sample['image'], sample['label']
        
        # 归一化到[0, 1]
        image = (image - image.min()) / (image.max() - image.min() + 1e-8)
        
        image = image[np.newaxis, ...]
        image_tensor = torch.from_numpy(image).float()
        
        resized_image = F.interpolate(
            image_tensor.unsqueeze(0),
            size=self.output_size,
            mode='trilinear',
            align_corners=False
        ).squeeze(0).squeeze(0)
        
        # 应用数据增强
        if self.augment:
            resized_image = self.augmentation(resized_image)
        
        return {
            'image': resized_image,
            'label': torch.tensor(label, dtype=torch.long),
            'image_path': sample['image_path'],
            'subject_id': sample['subject_id'],
            'subject_name': sample['subject_name'],
            'original_shape': image.shape[1:],
            'image_header': sample['image_header']
        }

class MedicalImageDataset(Dataset):
    """医学影像数据集加载器"""
    
    def __init__(self, data_dir, label_excel_path, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        
        try:
            self.label_df = pd.read_excel(label_excel_path, header=0)
            
            if len(self.label_df.columns) >= 3:
                self.label_df.columns = ['ID', '姓名', '标签']
            else:
                raise ValueError("Excel文件应该包含至少3列：ID、姓名、标签")
                
            self.label_df['ID'] = self.label_df['ID'].astype(str)
            
            print(f"成功读取标签文件，共有 {len(self.label_df)} 个样本")
            print("标签分布：")
            print(self.label_df['标签'].value_counts())
            
        except Exception as e:
            raise ValueError(f"无法读取Excel文件 {label_excel_path}: {e}")
        
        self.subject_folders = [
            f for f in os.listdir(data_dir) 
            if os.path.isdir(os.path.join(data_dir, f))
        ]
        
        self.valid_subjects = []
        missing_labels = []
        missing_images = []
        
        for subj_id in self.subject_folders:
            subj_dir = os.path.join(data_dir, subj_id)
            image_path = os.path.join(subj_dir, f"{subj_id}_image.nrrd")
            
            if not os.path.exists(image_path):
                missing_images.append(subj_id)
                continue
            
            label_row = self.label_df[self.label_df['ID'] == subj_id]
            if label_row.empty:
                missing_labels.append(subj_id)
                continue
            
            label = label_row.iloc[0]['标签']
            name = label_row.iloc[0]['姓名']
            
            self.valid_subjects.append({
                'id': subj_id,
                'image_path': image_path,
                'label': label,
                'name': name
            })
        
        if missing_images:
            print(f"警告: 以下ID缺少图像文件: {missing_images}")
        if missing_labels:
            print(f"警告: 以下ID在Excel文件中未找到标签: {missing_labels}")
        
        print(f"有效样本数量: {len(self.valid_subjects)}")
        self.valid_subjects.sort(key=lambda x: int(x['id']) if x['id'].isdigit() else float('inf'))
    
    def __len__(self):
        return len(self.valid_subjects)
    
    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
            
        subject_info = self.valid_subjects[idx]
        image_path = subject_info['image_path']
        label = subject_info['label']
        subject_id = subject_info['id']
        subject_name = subject_info['name']
        
        try:
            image_data, image_header = nrrd.read(image_path)
        except Exception as e:
            raise ValueError(f"无法读取图像文件 {image_path}: {e}")
        
        image = np.array(image_data, dtype=np.float32)
        
        sample = {
            'image': image,
            'label': label,
            'image_path': image_path,
            'subject_id': subject_id,
            'subject_name': subject_name,
            'image_header': image_header
        }
        
        if self.transform:
            sample = self.transform(sample)
            
        return sample
    
    def get_label_distribution(self):
        labels = [subject['label'] for subject in self.valid_subjects]
        unique, counts = np.unique(labels, return_counts=True)
        return dict(zip(unique, counts))

def get_dataloader(data_dir, label_excel_path, target_size, batch_size=1, 
                   shuffle=True, num_workers=0, augment=False):
    transform = ResizeTransform(target_size, augment=augment)
    dataset = MedicalImageDataset(data_dir, label_excel_path, transform=transform)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers
    )
    return dataloader, dataset

# ==================== Transformer模型部分 ====================

class PatchEmbedding3D(nn.Module):
    def __init__(self, img_size=(64, 512, 512), patch_size=(8, 32, 32), in_channels=1, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        
        self.num_patches = (img_size[0] // patch_size[0]) * \
                          (img_size[1] // patch_size[1]) * \
                          (img_size[2] // patch_size[2])
        
        self.projection = nn.Conv3d(
            in_channels, embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )
        
    def forward(self, x):
        B, C, D, H, W = x.shape
        
        assert D == self.img_size[0] and H == self.img_size[1] and W == self.img_size[2], \
            f"输入尺寸 {(D, H, W)} 与期望尺寸 {self.img_size} 不匹配"
        
        x = self.projection(x)
        x = x.flatten(2).transpose(1, 2)
        
        return x

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        assert self.head_dim * num_heads == embed_dim, "embed_dim必须能被num_heads整除"
        
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Linear(embed_dim, embed_dim)
        
    def forward(self, x):
        batch_size, seq_len, embed_dim = x.shape
        
        qkv = self.qkv(x).reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        out = torch.matmul(attention_weights, v)
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, embed_dim)
        out = self.projection(out)
        
        return out

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attention = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        
        hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout)
        )
        
    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class MedicalVisionTransformer3D(nn.Module):
    def __init__(self, 
                 img_size=(64, 512, 512),
                 patch_size=(8, 32, 32),
                 in_channels=1,
                 num_classes=2,
                 embed_dim=768,
                 num_layers=12,
                 num_heads=12,
                 mlp_ratio=4,
                 dropout=0.1):
        super().__init__()
        
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        
        self.patch_embed = PatchEmbedding3D(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches
        
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, embed_dim))
        self.dropout = nn.Dropout(dropout)
        
        self.transformer_layers = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(num_layers)
        ])
        
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        
        self.init_weights()
        
    def init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        
        def _init_weights(m):
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
                
        self.apply(_init_weights)
    
    def forward(self, x):
        batch_size = x.shape[0]
        
        x = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        
        x = x + self.pos_embed
        x = self.dropout(x)
        
        for layer in self.transformer_layers:
            x = layer(x)
        
        x = self.norm(x)
        cls_output = x[:, 0]
        logits = self.head(cls_output)
        
        return logits

# ==================== 标签平滑损失 ====================

class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing
    
    def forward(self, pred, target):
        n_classes = pred.size(-1)
        log_preds = F.log_softmax(pred, dim=-1)
        
        loss = -log_preds.sum(dim=-1).mean()
        nll = F.nll_loss(log_preds, target, reduction='mean')
        
        return (1 - self.smoothing) * nll + self.smoothing * loss / n_classes

# ==================== Warmup学习率调度器 ====================

class WarmupCosineSchedule:
    def __init__(self, optimizer, warmup_steps, total_steps, min_lr=1e-6):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        self.base_lr = optimizer.param_groups[0]['lr']
        self.current_step = 0
    
    def step(self):
        self.current_step += 1
        
        if self.current_step < self.warmup_steps:
            # Warmup阶段
            lr = self.base_lr * self.current_step / self.warmup_steps
        else:
            # Cosine退火阶段
            progress = (self.current_step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            lr = self.min_lr + (self.base_lr - self.min_lr) * 0.5 * (1 + math.cos(math.pi * progress))
        
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        
        return lr

# ==================== 训练和评估函数（无进度条版本）====================

def train_epoch(model, dataloader, criterion, optimizer, scheduler, device, epoch):
    """训练一个epoch - 无进度条版本"""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    for batch_idx, batch in enumerate(dataloader):
        images = batch['image'].to(device)
        labels = batch['label'].to(device)
        
        if len(images.shape) == 4:
            images = images.unsqueeze(1)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        
        total_loss += loss.item()
        predictions = torch.argmax(outputs, dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)
    
    epoch_loss = total_loss / len(dataloader)
    epoch_acc = correct / total
    
    return epoch_loss, epoch_acc

def validate_epoch(model, dataloader, criterion, device):
    """验证一个epoch - 无进度条版本"""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for batch in dataloader:
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            
            if len(images.shape) == 4:
                images = images.unsqueeze(1)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            predictions = torch.argmax(outputs, dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
            
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    epoch_loss = total_loss / len(dataloader)
    epoch_acc = correct / total
    
    return epoch_loss, epoch_acc, all_predictions, all_labels

def train_model_improved(model, train_loader, val_loader, num_epochs=100, 
                        base_lr=1e-4, device='cuda', label_smoothing=0.1):
    """改进的训练函数"""
    
    # 使用标签平滑
    criterion = LabelSmoothingCrossEntropy(smoothing=label_smoothing)
    
    optimizer = optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.01)
    
    # Warmup + Cosine学习率调度
    total_steps = num_epochs * len(train_loader)
    warmup_steps = int(0.1 * total_steps)  # 10% warmup
    scheduler = WarmupCosineSchedule(optimizer, warmup_steps, total_steps)
    
    train_losses, train_accs = [], []
    val_losses, val_accs = [], []
    
    best_val_acc = 0.0
    patience_counter = 0
    patience = 20
    
    print(f"\n{'='*60}")
    print(f"开始训练 - 改进版")
    print(f"{'='*60}")
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"训练集大小: {len(train_loader.dataset)}")
    print(f"验证集大小: {len(val_loader.dataset)}")
    print(f"标签平滑: {label_smoothing}")
    print(f"Warmup步数: {warmup_steps}")
    print(f"{'='*60}\n")
    
    for epoch in range(num_epochs):
        # 训练
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, scheduler, device, epoch
        )
        
        # 验证
        val_loss, val_acc, val_preds, val_labels = validate_epoch(
            model, val_loader, criterion, device
        )
        
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        
        # 打印epoch结果
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch+1:3d}/{num_epochs} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
              f"LR: {current_lr:.6f}")
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), 'best_improved_model.pth')
            print(f"  ✓ 新的最佳验证准确率: {val_acc:.4f}")
        else:
            patience_counter += 1
        
        # 早停
        if patience_counter >= patience:
            print(f"\n早停触发！最佳验证准确率: {best_val_acc:.4f}")
            break
        
        # 详细报告（每20个epoch）
        if (epoch + 1) % 20 == 0:
            print(f"\n--- Epoch {epoch+1} 详细报告 ---")
            print(classification_report(val_labels, val_preds, 
                                      target_names=['T0', 'T1'], 
                                      digits=4))
            print("-" * 50 + "\n")
    
    # 加载最佳模型
    model.load_state_dict(torch.load('best_improved_model.pth'))
    print(f"\n已加载最佳模型 (验证准确率: {best_val_acc:.4f})")
    
    return {
        'train_losses': train_losses,
        'train_accs': train_accs,
        'val_losses': val_losses,
        'val_accs': val_accs,
        'best_val_acc': best_val_acc
    }

def evaluate_model(model, dataloader, device, tta=False):
    """全面评估模型"""
    model.eval()
    all_predictions = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for batch in dataloader:
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            
            if len(images.shape) == 4:
                images = images.unsqueeze(1)
            
            if tta:
                # 测试时增强
                outputs_list = []
                
                # 原始图像
                outputs = model(images)
                outputs_list.append(outputs)
                
                # 水平翻转
                outputs = model(torch.flip(images, dims=[3]))
                outputs_list.append(outputs)
                
                # 垂直翻转
                outputs = model(torch.flip(images, dims=[4]))
                outputs_list.append(outputs)
                
                # 平均预测
                outputs = torch.stack(outputs_list).mean(dim=0)
            else:
                outputs = model(images)
            
            probabilities = F.softmax(outputs, dim=1)
            predictions = torch.argmax(outputs, dim=1)
            
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probabilities.cpu().numpy())
    
    accuracy = accuracy_score(all_labels, all_predictions)
    
    print(f"\n{'='*50}")
    print(f"模型评估结果 {'(带TTA)' if tta else ''}")
    print(f"{'='*50}")
    print(f"总体准确率: {accuracy:.4f}")
    print(f"\n详细分类报告:")
    print(classification_report(all_labels, all_predictions, 
                              target_names=['T0', 'T1'], 
                              digits=4))
    
    print(f"\n混淆矩阵:")
    cm = confusion_matrix(all_labels, all_predictions)
    print(cm)
    
    return accuracy, all_predictions, all_labels, all_probs

def plot_training_curves(train_losses, train_accs, val_losses, val_accs):
    """绘制训练曲线"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    ax1.plot(train_losses, label='训练损失', color='blue', alpha=0.7)
    ax1.plot(val_losses, label='验证损失', color='red', alpha=0.7)
    ax1.set_title('训练和验证损失', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(train_accs, label='训练准确率', color='blue', alpha=0.7)
    ax2.plot(val_accs, label='验证准确率', color='red', alpha=0.7)
    ax2.set_title('训练和验证准确率', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('improved_training_curves.png', dpi=300, bbox_inches='tight')
    plt.show()

# ==================== 主程序 ====================

if __name__ == "__main__":
    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    data_directory = "./data"
    excel_file_path = "./label.xlsx"
    target_size = (64, 512, 512)
    
    try:
        # 创建数据集（带数据增强）
        print("\n加载训练数据（带数据增强）...")
        train_dataloader_full, train_dataset = get_dataloader(
            data_dir=data_directory,
            label_excel_path=excel_file_path,
            target_size=target_size,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            augment=True  # 训练时启用数据增强
        )
        
        # 创建验证数据集（不带数据增强）
        print("加载验证数据（不带数据增强）...")
        val_dataloader_full, val_dataset = get_dataloader(
            data_dir=data_directory,
            label_excel_path=excel_file_path,
            target_size=target_size,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            augment=False  # 验证时不增强
        )
        
        print(f"数据集大小: {len(train_dataset)}")
        print(f"标签分布: {train_dataset.get_label_distribution()}")
        
        # 划分数据集
        train_size = int(0.8 * len(train_dataset))
        val_size = len(train_dataset) - train_size
        
        train_indices = list(range(train_size))
        val_indices = list(range(train_size, len(train_dataset)))
        
        # 使用子集
        from torch.utils.data import Subset
        train_subset = Subset(train_dataset, train_indices)
        val_subset = Subset(val_dataset, val_indices)
        
        # 创建DataLoader
        train_loader = DataLoader(train_subset, batch_size=2, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_subset, batch_size=2, shuffle=False, num_workers=0)
        
        print(f"训练集大小: {len(train_subset)}")
        print(f"验证集大小: {len(val_subset)}")
        
        # 创建模型
        print("\n创建改进的ViT模型...")
        model = MedicalVisionTransformer3D(
            img_size=target_size,
            patch_size=(16, 64, 64),  # 中等patch大小
            in_channels=1,
            num_classes=2,
            embed_dim=256,    # 中等嵌入维度
            num_layers=6,     # 中等层数
            num_heads=8,      # 中等注意力头
            mlp_ratio=4,
            dropout=0.2       # 适度dropout
        ).to(device)
        
        param_count = sum(p.numel() for p in model.parameters())
        print(f"模型参数数量: {param_count:,}")
        
        # 开始训练
        print("\n" + "="*60)
        print("开始改进版训练")
        print("="*60)
        
        history = train_model_improved(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=150,
            base_lr=5e-4,  # 稍高的初始学习率
            device=device,
            label_smoothing=0.1  # 标签平滑
        )
        
        # 最终评估（不带TTA）
        print("\n" + "="*60)
        print("最终评估（无TTA）")
        print("="*60)
        val_accuracy, _, _, _ = evaluate_model(model, val_loader, device, tta=False)
        
        # 最终评估（带TTA）
        print("\n" + "="*60)
        print("最终评估（带TTA）")
        print("="*60)
        val_accuracy_tta, _, _, _ = evaluate_model(model, val_loader, device, tta=True)
        
        # 绘制训练曲线
        plot_training_curves(
            history['train_losses'], history['train_accs'],
            history['val_losses'], history['val_accs']
        )
        
        
        
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()