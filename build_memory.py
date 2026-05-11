import torch
import json
import os
import numpy as np
from PIL import Image
from torchvision import transforms
from model import ProtoNet

print("⏳ 正在启动记忆卡生成程序...")
model = ProtoNet()
model.load_state_dict(torch.load('dog_protonet_weights.pth', map_location='cpu'))
model.eval()

# 保持与 Android 端完全一致的预处理，保证“视觉”对齐
transform = transforms.Compose([
    transforms.Resize(256),       
    transforms.CenterCrop(224),   
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

memory_card = {}
data_dir = "./data/stanford_dogs/Images" 

print("⏳ 正在生成 576维对齐版 + L2归一化 + 纯净命名的特征库...")
with torch.no_grad():
    for breed_name in os.listdir(data_dir):
        breed_folder = os.path.join(data_dir, breed_name)
        if not os.path.isdir(breed_folder): continue
        
        # 💡 补丁：去除 n020xxxx- 前缀，只留干净的英文狗名 (如: Husky)
        clean_name = breed_name.split('-')[-1]
        
        image_files = os.listdir(breed_folder)[:15] 
        features_list = []
        
        for f in image_files:
            try:
                img = Image.open(os.path.join(breed_folder, f)).convert('RGB')
                input_tensor = transform(img).unsqueeze(0)
                
                # 使用完整的 model 调用，走 adaptive_avg_pool2d，确保输出 576 维
                feat = model(input_tensor).flatten().numpy()
                feat = feat / (np.linalg.norm(feat) + 1e-6) # L2 归一化
                features_list.append(feat)
            except Exception as e:
                continue
        
        if features_list:
            avg_feat = np.mean(features_list, axis=0)
            avg_feat = avg_feat / (np.linalg.norm(avg_feat) + 1e-6) # 融合后再次归一化
            memory_card[clean_name] = avg_feat.tolist()

with open("dog_memory.json", "w", encoding="utf-8") as f:
    json.dump(memory_card, f, ensure_ascii=False)
print("🎉 纯净版 120种狗记忆卡已就绪！")
print("👉 请将新生成的 'dog_memory.json' 放入 Android 项目的 assets 目录下。")