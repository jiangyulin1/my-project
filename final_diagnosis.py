import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# --- 1. 强制初始化绘图环境（避开中文方块） ---
plt.rcdefaults()
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']

# --- 2. 模型结构定义（必须与训练时一致） ---
class MultiModalFusionModel(nn.Module):
    def __init__(self):
        super(MultiModalFusionModel, self).__init__()
        # 影像分支
        self.cnn_branch = models.resnet50(weights=None)
        self.cnn_branch.fc = nn.Identity()
        # 临床分支
        self.mlp_branch = nn.Sequential(
            nn.Linear(3, 16),
            nn.ReLU(),
            nn.Linear(16, 32),
            nn.ReLU()
        )
        # 融合分类
        self.classifier = nn.Sequential(
            nn.Linear(2048 + 32, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 2)
        )

    def forward(self, img, clinical):
        feat_img = self.cnn_branch(img)
        feat_clinical = self.mlp_branch(clinical)
        combined = torch.cat((feat_img, feat_clinical), dim=1)
        return self.classifier(combined)

# --- 3. 不确定性推理逻辑 (MC Dropout) ---
def predict_with_uncertainty(model, img, clinical, iterations=20):
    model.train() # 保持Dropout开启
    preds = []
    with torch.no_grad():
        for _ in range(iterations):
            out = torch.softmax(model(img, clinical), dim=1)
            preds.append(out.cpu().numpy())
    preds = np.array(preds)
    return preds.mean(axis=0), preds.std(axis=0)

# --- 4. 执行预测与生成报告 ---
def generate_report():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Current Device: {device}")

    # A. 加载模型（兼容CPU/GPU）
    model = MultiModalFusionModel().to(device)
    model_path = "pneumonia_fusion_model.pth"
    if not os.path.exists(model_path):
        print(f"Error: {model_path} not found!")
        return
    
    # 核心：使用 map_location 确保在任何环境下都能加载
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # B. 读取测试集数据
    data = pd.read_csv("metadata_test.csv")
    idx = np.random.randint(0, len(data))
    
    # C. 处理图像
    img_name = data.iloc[idx, 0]
    img_path = os.path.join("data/chest_xray", img_name)
    raw_image = Image.open(img_path).convert('RGB')
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    img_tensor = transform(raw_image).unsqueeze(0).to(device)
    
    # D. 处理临床数据 (确保这里的顺序与 metadata_test.csv 一致：Temp, WBC, CRP)
    clinical_data = data.iloc[idx, 1:4].values.astype('float32')
    clinical_tensor = torch.tensor(clinical_data).unsqueeze(0).to(device)
    true_label = int(data.iloc[idx, 4])

    # E. 运行预测
    mean_p, std_p = predict_with_uncertainty(model, img_tensor, clinical_tensor)
    pred_class = np.argmax(mean_p)
    conf = mean_p[0][pred_class]
    uncertainty = std_p.mean()

    # --- 5. 绘图与保存 (修改此处文字报告内容) ---
    fig = plt.figure(figsize=(8, 10), facecolor='white')
    
    # 子图1：X光片 (保持不变)
    ax1 = fig.add_subplot(2, 1, 1)
    ax1.imshow(raw_image)
    actual_str = "PNEUMONIA" if true_label == 1 else "NORMAL"
    ax1.set_title(f"X-Ray Sample (ID: {idx}, Actual: {actual_str})", fontsize=14)
    ax1.axis('off')

    # 子图2：文字报告 (重点修改位置)
    ax2 = fig.add_subplot(2, 1, 2)
    ax2.axis('off')
    
    res_str = "PNEUMONIA" if pred_class == 1 else "NORMAL"
    # 注意：这里的阈值应与你论文正文讨论的一致（建议设为 0.0015 或根据实验调整）
    eval_str = "REFER TO EXPERT" if uncertainty > 0.01 else "CONFIDENT" 
    
    report = (
        f"----- AI DIAGNOSIS REPORT -----\n\n"
        f"PREDICTED CLASS : {res_str}\n"
        f"MODEL CONFIDENCE: {conf:.2%}\n"
        f"UNCERTAINTY SCORE: {uncertainty:.4f}\n"
        f"-------------------------------\n"
        f"CLINICAL INDICATORS:\n"
        f"- Temperature: {clinical_data[0]:.1f} C\n"
        f"- WBC Count: {clinical_data[1]:.2f} 10^9/L\n"
        f"- CRP Level: {clinical_data[2]:.2f} mg/L\n\n"  # 检查这里是否确实是 CRP Level
        f"SYSTEM STATUS: {eval_str}"
    )
    
    ax2.text(0.1, 0.5, report, fontsize=12, family='monospace', va='center', linespacing=2)

    output_file = f"FINAL_REPORT_PNEUMONIA_{idx}.png"
    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    print(f"Successfully generated: {output_file}")
    plt.show()

if __name__ == "__main__":
    generate_report()