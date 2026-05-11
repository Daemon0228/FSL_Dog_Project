import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# 导入咱们的基建代码
from dataset import dataset
from sampler import CategoriesSampler
from model import ProtoNet, euclidean_dist

# 1. 唤醒咱们炼好的“大脑”
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ProtoNet().to(device)

# 核心步骤：把刚才保存的记忆权重加载进模型
model.load_state_dict(torch.load('dog_protonet_weights.pth'))
# 开启测试模式（这一步极其关键，会关闭训练时的随机失活等机制，让输出更稳定）
model.eval() 
print("🧠 模型大脑已成功加载，准备接受测试！")

# 2. 准备一场“期末考试”
n_way = 5       # 依然是抽 5 种狗
n_support = 5   # 给 5 张参考图
n_query = 3     # 为了打印出来不刷屏，咱们每种狗只拿 3 张图来做测试 (共 15 道题)

test_sampler = CategoriesSampler(dataset.targets, 1, n_way, n_support + n_query)
test_loader = DataLoader(dataset, batch_sampler=test_sampler, pin_memory=True)

# 3. 开始闭卷考试
print("📝 正在抽取随机考卷...")
with torch.no_grad(): # 测试阶段不需要反向传播，这行代码能大幅节省显存并提速
    for batch in test_loader:
        x, _ = batch
        x = x.to(device)

        # 让模型看图并提取特征
        z = model(x)
        z = z.view(n_support + n_query, n_way, -1)

        # 拆分参考答案和测试题
        z_support = z[:n_support]
        z_query = z[n_support:]

        # 计算这 5 种狗的“终极原型”
        z_proto = z_support.mean(dim=0)
        z_query = z_query.contiguous().view(n_query * n_way, -1)

        # 计算距离并得出预测
        dists = euclidean_dist(z_query, z_proto)
        log_p_y = F.log_softmax(-dists, dim=1)
        _, y_hat = log_p_y.max(1) # 模型给出的预测答案索引

        # 生成标准答案
        target = torch.arange(n_way).repeat(n_query).to(device)

        # 批改这 15 道题
        correct = torch.eq(y_hat, target).sum().item()
        total = n_query * n_way
        acc = (correct / total) * 100

        print("\n📊 【阅卷结果】")
        print(f"总测试图片: {total} 张")
        print(f"模型答对: {correct} 张")
        print(f"本局考试准确率: {acc:.2f}%\n")

        print("🔍 【前 5 题详细答题卡示例】:")
        for i in range(5):
            status = "✅ 答对" if y_hat[i] == target[i] else "❌ 答错"
            print(f"第 {i+1} 题: 正确答案是狗 {target[i].item()}  -->  模型预测是狗 {y_hat[i].item()} | {status}")