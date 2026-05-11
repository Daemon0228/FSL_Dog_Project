import torch
import torchvision.models as models
from torch.utils.mobile_optimizer import optimize_for_mobile

print("⏳ 正在初始化测试模型...")
# 加载一个轻量级的 ResNet18 作为测试大脑
model = models.resnet18(pretrained=False)

# 强制将输出层改为 7 个类别（为了完美匹配咱们安卓 Java 代码里的 7 种狗）
model.fc = torch.nn.Linear(model.fc.in_features, 7)

# ⚠️ 关键步骤：切换到推理模式
model.eval()

print("⏳ 正在进行移动端格式转换...")
# 构造一个符合手机摄像头输入尺寸的占位张量 (1张图, 3通道, 224x224)
example_input = torch.rand(1, 3, 224, 224)

# 使用 JIT 追踪计算图
traced_script_module = torch.jit.trace(model, example_input)

# 专为 Android 进行轻量化优化
optimized_traced_model = optimize_for_mobile(traced_script_module)

# 导出最终的 ptl 文件
output_path = "dog_model_android.ptl"
optimized_traced_model._save_for_lite_interpreter(output_path)

print(f"✅ 大功告成！文件已生成：{output_path}")
print("👉 现在请把左侧目录里新冒出来的 dog_model_android.ptl 文件，用鼠标拖进 Android Studio 的 app/src/main/assets 文件夹里！")