<div align="center">

# FSL Dog Project

**Prototypical Network (MobileNetV3-Small) few-shot dog breed recognition pipeline — from episodic training and prototype memory bank construction to PyTorch Mobile Lite (`.ptl`) export.**

<p>
  <a href="README_ZH.md">简体中文</a> ·
  <a href="https://github.com/Daemon0228/DogClassifier">Companion Android App (DogClassifier)</a> ·
  <a href="#pipeline-architecture">Architecture</a> ·
  <a href="#results">Results</a>
</p>

<p>
  <img src="https://img.shields.io/badge/Python-PyTorch_%7C_TorchVision-ee4c2c?style=flat-square" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Backbone-MobileNetV3--Small_(576--d)-0f766e?style=flat-square" alt="MobileNetV3" />
  <img src="https://img.shields.io/badge/Deploy-PyTorch_Mobile_Lite_(.ptl)-2563eb?style=flat-square" alt="PyTorch Mobile" />
  <img src="https://img.shields.io/badge/License-MIT-475569?style=flat-square" alt="MIT License" />
</p>

</div>

---

## Overview

**FSL Dog Project** implements an end-to-end **Few-Shot Learning (Prototypical Network)** training and mobile-export workflow. Instead of retraining a heavy classifier head for every new breed, a pretrained **MobileNetV3-Small** encoder maps each image to a **576-dimensional embedding**, compares Euclidean distance against a lightweight JSON prototype memory bank (`dog_memory.json`), and exports cleanly via `torch.jit.script` + `optimize_for_mobile` into `.ptl` for on-device Android inference in [**DogClassifier**](https://github.com/Daemon0228/DogClassifier).

---

## Pipeline Architecture

```mermaid
flowchart LR
    Data["Dog Breed Dataset<br/>(dataset.py + episodic sampler.py)"] --> Train["ProtoNet Training<br/>(MobileNetV3-Small -> 576-d + Euclidean Dist)"]
    Train --> Mem["Prototype Memory Bank<br/>(build_memory.py -> dog_memory.json)"]
    Train --> Exp["Mobile Export<br/>(export_model.py: torch.jit.script + optimize_for_mobile)"]
    Exp --> PTL["feature_extractor_android_v_final.ptl"]
    Mem & PTL --> App["Android On-Device Inference<br/>(Daemon0228/DogClassifier)"]
```

---

## Results

| Training Curves | Confusion Matrix |
| :---: | :---: |
| ![Training Curves](training_curves_99percent.png) | ![Confusion Matrix](confusion_matrix.png) |

---

## Key Files

| File | Responsibility |
| :--- | :--- |
| `model.py` | `ProtoNet` encoder (`MobileNetV3-Small` + adaptive avg pool to 576-d) & Euclidean distance |
| `dataset.py` / `sampler.py` | Episodic N-way K-shot sampler and dataset loader |
| `train.py` | Metric-learning training loop and weight checkpointing |
| `build_memory.py` | Computes per-breed prototype centroids saved to `dog_memory.json` |
| `export_model.py` / `export_test.py` | TorchScript tracing, mobile operator fusion, and `.ptl` verification |
| `draw_curve.py` / `draw_cm.py` | Training curve and confusion matrix visualization |

## License

Released under the [MIT License](LICENSE).
