<div align="center">

# FSL Dog Project（小样本犬种识别与移动端模型导出）

**基于原型网络（ProtoNet + MobileNetV3-Small）的小样本犬种分类训练、特征记忆库构建与 PyTorch Mobile Lite（`.ptl`）端侧导出流水线。**

<p>
  <a href="README.md">English</a> ·
  <a href="https://github.com/Daemon0228/DogClassifier">配套 Android 端侧推理 App (DogClassifier)</a>
</p>

<p>
  <img src="https://img.shields.io/badge/Python-PyTorch_%7C_TorchVision-ee4c2c?style=flat-square" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Backbone-MobileNetV3--Small_(576维)-0f766e?style=flat-square" alt="MobileNetV3" />
  <img src="https://img.shields.io/badge/Deploy-PyTorch_Mobile_Lite_(.ptl)-2563eb?style=flat-square" alt="PyTorch Mobile" />
  <img src="https://img.shields.io/badge/License-MIT-475569?style=flat-square" alt="MIT License" />
</p>

</div>

---

## 项目简介

本项目实现了从**小样本度量学习训练**到**手机端离线推理导出**的完整闭环：采用轻量化 **MobileNetV3-Small** 作为特征编码器输出 576 维特征向量，通过欧氏距离构建各类别原型中心（`dog_memory.json`），最终经 `torch.jit.script` 与 `optimize_for_mobile` 算子融合导出为 `.ptl` 模型文件，直接部署在配套安卓应用 [**DogClassifier**](https://github.com/Daemon0228/DogClassifier) 中本地运行。

---

## 训练与导出流水线

```mermaid
flowchart LR
    Data["犬种数据集<br/>(dataset.py + N-way K-shot sampler.py)"] --> Train["ProtoNet 训练<br/>(MobileNetV3-Small -> 576维特征 + 欧氏距离)"]
    Train --> Mem["原型记忆库构建<br/>(build_memory.py -> dog_memory.json)"]
    Train --> Exp["移动端算子融合导出<br/>(export_model.py -> .ptl)"]
    Mem & Exp --> App["Android 手机端离线推理<br/>(Daemon0228/DogClassifier)"]
```

---

## 实验可视化结果

| 训练曲线 | 混淆矩阵 |
| :---: | :---: |
| ![Training Curves](training_curves_99percent.png) | ![Confusion Matrix](confusion_matrix.png) |

## License

[MIT License](LICENSE)
