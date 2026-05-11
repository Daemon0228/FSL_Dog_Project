import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

class ProtoNet(nn.Module):
    def __init__(self):
        super(ProtoNet, self).__init__()
        # 1. 载入官方预训练的 MobileNetV3 作为特征提取器 (Encoder)
        # 使用最新的 weights 参数代替老版本的 pretrained=True
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
        self.encoder = mobilenet_v3_small(weights=weights).features

    def forward(self, x):
        # 将图片输入网络，提取特征图
        x = self.encoder(x)
        # 全局平均池化，将特征图压缩成一维向量 (就像给每只狗生成一个数字身份证)
        x = F.adaptive_avg_pool2d(x, 1).view(x.size(0), -1)
        return x

def euclidean_dist(x, y):
    """
    2. 计算欧氏距离的核心算法 (小样本学习的灵魂)
    对比查询样本 (Query) 和原型 (Prototype) 的距离
    """
    n = x.size(0)
    m = y.size(0)
    d = x.size(1)
    if d != y.size(1):
        raise Exception("特征维度不匹配！")

    x = x.unsqueeze(1).expand(n, m, d)
    y = y.unsqueeze(0).expand(n, m, d)
    
    # 距离越小，说明两张图片里的狗长得越像
    return torch.pow(x - y, 2).sum(2)