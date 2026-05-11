import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import warnings
warnings.filterwarnings("ignore") # 忽略一些无伤大雅的警告信息

# 导入咱们亲手打下的江山
from dataset import dataset
from sampler import CategoriesSampler
from model import ProtoNet, euclidean_dist

# ==========================================
# 1. 核心大局观：设置小样本超参数
# ==========================================
# 自动检测刚才点亮的 GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔥 计算引擎就绪，当前正在使用: {device}")

# 小样本学习的黄金标准：5-way 5-shot
n_way = 5       # 每次考试随机抽 5 种狗
n_support = 5   # 每种狗给 5 张图作为参考答案 (Support Set)
n_query = 15    # 每种狗给 15 张图用来做测试题 (Query Set)

# 💡 终极训练补丁：训练量拉满，彻底解决“欠拟合”与“不认人”的问题
n_epochs = 1000   # 跑 500 轮
n_episodes = 100 # 每一轮进行 100 次“抽考”

# ==========================================
# 2. 召唤模型与出题官
# ==========================================
model = ProtoNet().to(device)
# 使用深度学习界最稳的 Adam 优化器
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 将出题官 (Sampler) 和数据源绑定
train_sampler = CategoriesSampler(dataset.targets, n_episodes, n_way, n_support + n_query)
# DataLoader 现在不再是按顺序拿图，而是按照 sampler 的规则出卷子
train_loader = DataLoader(dataset, batch_sampler=train_sampler, pin_memory=True)

# ==========================================
# 3. 炼丹炉开火：元训练循环
# ==========================================
print("🚀 开始小样本模型元训练 (共 500 轮)...")

for epoch in range(1, n_epochs + 1):
    model.train()
    total_loss = 0.0
    total_acc = 0.0

    # 抽取每一份考卷 (batch)
    for i, batch in enumerate(train_loader, 1):
        x, _ = batch  # 拿到考卷上的所有图片
        x = x.to(device)

        # 把图片喂进 MobileNetV3 提取特征
        z = model(x) 
        
        # 整理特征的形状，按照采样器的交错排列格式进行还原
        z = z.view(n_support + n_query, n_way, -1)
        
        # 划重点：拆分“参考答案”和“测试题”
        z_support = z[:n_support] # 取前 5 张做参考
        z_query = z[n_support:]   # 取剩下的做题

        # 将 5 张参考图特征求平均，得到这个狗品种的“终极原型 (Prototype)”
        z_proto = z_support.mean(dim=0) 
        
        # 把测试题铺平，准备计算距离
        z_query = z_query.contiguous().view(n_query * n_way, -1)
        
        # 核心算法：计算测试题特征与各个原型之间的“欧氏距离”
        dists = euclidean_dist(z_query, z_proto)
        
        # 距离越小，概率越大
        log_p_y = F.log_softmax(-dists, dim=1)
        
        # 生成标准答案标签 (因为我们的 sampler 是交错取数据的)
        target = torch.arange(n_way).repeat(n_query).to(device)
        
        # 批改作业：计算损失 (Loss) 和 准确率 (Accuracy)
        loss = F.nll_loss(log_p_y, target)
        _, y_hat = log_p_y.max(1)
        acc = torch.eq(y_hat, target).float().mean()
        
        # 权重更新三步曲
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        total_acc += acc.item()
    
    # 播报战况
    avg_loss = total_loss / n_episodes
    avg_acc = total_acc / n_episodes
    print(f"Epoch [{epoch:03d}/{n_epochs}] | Loss: {avg_loss:.4f} | Accuracy: {(avg_acc*100):.2f}%")

    # 💡 补丁：每 50 轮自动存一次档，防止中间断电白跑
    if epoch % 50 == 0:
        torch.save(model.state_dict(), f'dog_protonet_weights_epoch_{epoch}.pth')
        print(f"💾 第 {epoch} 轮快照已保存")

print("🎉 恭喜！500轮地狱级训练完成！")
# 把最终炼出的模型权重保存下来，为之后的移动端导出做准备
torch.save(model.state_dict(), 'dog_protonet_weights.pth')
print("💾 最终模型权重已成功存档为 dog_protonet_weights.pth")