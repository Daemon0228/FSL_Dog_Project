import os
import torch
from torchvision import datasets, transforms

# 1. 定义数据预处理
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 2. 设置路径 (一定要确保这个路径能对应到你粘贴的地方)
# 如果你按我说的做，路径就是下面这个
data_dir = './data/stanford_dogs/Images'

try:
    # 这一步是任务(1)的基础：加载原始数据集
    dataset = datasets.ImageFolder(root=data_dir, transform=transform)
    print("✅ 数据集加载成功！")
    print(f"📊 狗的品种数量: {len(dataset.classes)}")
    print(f"🖼️ 图片总数: {len(dataset)}")
except Exception as e:
    print(f"❌ 加载失败！请检查路径。报错: {e}")