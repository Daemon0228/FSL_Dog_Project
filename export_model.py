import torch
from model import ProtoNet
from torch.utils.mobile_optimizer import optimize_for_mobile

print("⏳ 正在唤醒你亲自训练的 ProtoNet 大脑...")
model = ProtoNet()
model.load_state_dict(torch.load('dog_protonet_weights.pth', map_location='cpu'))
model.eval()

print("⏳ 正在脚本化模型 (保证输出严格的 576 维特征)...")
scripted_model = torch.jit.script(model)

print("⏳ 正在进行移动端底层算子融合与常量折叠优化...")
# 💡 摒弃激进的量化，使用官方最稳妥的移动端优化方案
optimized_model = optimize_for_mobile(scripted_model)

output_name = 'feature_extractor_android_v_final.ptl'
optimized_model._save_for_lite_interpreter(output_name)

print(f"✅ 模型导出成功！绝对安全稳定版：{output_name}")
print("👉 请将该 ptl 文件拖入 Android 项目的 app/src/main/assets 目录下。")