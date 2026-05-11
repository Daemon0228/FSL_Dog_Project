import torch
import numpy as np

class CategoriesSampler():
    """
    小样本学习的核心：Episode 数据采样器 (N-way K-shot)
    每次随机抽取特定的几个类别，每个类别抽取特定的几张图片。
    """
    def __init__(self, label, n_batch, n_cls, n_per):
        self.n_batch = n_batch  # 一共进行多少次“考试” (比如跑 50 个 episode)
        self.n_cls = n_cls      # 每次考试挑几个“品种” (N-way，比如 5)
        self.n_per = n_per      # 每个品种一共挑几张图 (Support + Query，比如 5 + 15 = 20)

        label = np.array(label)
        self.m_ind = []
        # 将相同类别的图片索引打包在一起
        for i in range(max(label) + 1):
            ind = np.argwhere(label == i).reshape(-1)
            ind = torch.from_numpy(ind)
            self.m_ind.append(ind)

    def __len__(self):
        return self.n_batch

    def __iter__(self):
        for i_batch in range(self.n_batch):
            batch = []
            # 1. 随机选出 n_cls 个狗品种 (不重复)
            classes = torch.randperm(len(self.m_ind))[:self.n_cls]
            for c in classes:
                l = self.m_ind[c]
                # 2. 从这个品种里，随机抽出 n_per 张图片的索引
                pos = torch.randperm(len(l))[:self.n_per]
                batch.append(l[pos])
            
            # 3. 将抽出来的索引矩阵转置并拉平，按照交错顺序排列
            # 这一步非常重要，保证了后续切分 support/query 时的形状正确
            batch = torch.stack(batch).t().reshape(-1)
            yield batch