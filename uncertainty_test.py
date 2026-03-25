import torch
import torch.nn as nn
from torch.utils.data import DataLoader  # 加上这一行
from torchvision import transforms
from train_fusion import MultiModalFusionModel, MultiModalDataset
from PIL import Image
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score

def predict_with_uncertainty(model, img, clinical, iterations=20):
    """
    MC Dropout 核心函数：
    让模型对同一数据进行多次预测，计算方差
    """
    model.train()  # 关键：预测时开启 train 模式，从而激活 Dropout
    preds = []
    
    with torch.no_grad():
        for _ in range(iterations):
            output = model(img, clinical)
            # 转换为概率 (Softmax)
            prob = torch.softmax(output, dim=1)
            preds.append(prob.cpu().numpy())
            
    preds = np.array(preds) # 形状: [iterations, batch_size, num_classes]
    
    # 计算平均概率
    mean_prob = preds.mean(axis=0)
    # 计算标准差 (不确定性的度量)
    std_dev = preds.std(axis=0)
    
    return mean_prob, std_dev

def analyze_uncertainty():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- 正在使用设备: {device} 进行不确定性分析 ---")

    # 1. 数据加载
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    test_set = MultiModalDataset("metadata_test.csv", transform=transform)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False) # Batch size 必须是 1

    # 2. 模型加载
    model = MultiModalFusionModel().to(device)
    model.load_state_dict(torch.load("pneumonia_fusion_model.pth"))
    
    all_uncertainty_scores = []
    all_true_labels = []
    all_predicted_labels = []

    print("--- 批量计算测试集样本的不确定性 ---")
    for i, (images, clinical, labels) in enumerate(test_loader):
        images, clinical, labels = images.to(device), clinical.to(device), labels.to(device)
        
        # 获取 MC Dropout 预测和不确定性
        mean_prob, std_dev = predict_with_uncertainty(model, images, clinical)
        
        # 使用最大概率作为最终预测
        _, predicted_label = torch.max(torch.tensor(mean_prob), 1)
        
        # 不确定性得分：取标准差的均值
        uncertainty_score = std_dev.mean() 
        
        all_uncertainty_scores.append(uncertainty_score)
        all_true_labels.append(labels.item())
        all_predicted_labels.append(predicted_label.item())
        
        if (i+1) % 100 == 0:
            print(f"已处理 {i+1}/{len(test_loader)} 样本...")

    # 3. 结果分析与可视化 (论文图表)
    print("\n--- 不确定性分析完成，正在绘制图表 ---")
    
    all_uncertainty_scores = np.array(all_uncertainty_scores)
    all_true_labels = np.array(all_true_labels)
    all_predicted_labels = np.array(all_predicted_labels)

    # 绘制不确定性分布直方图
    plt.figure(figsize=(12, 6))
    sns.histplot(all_uncertainty_scores, bins=50, kde=True, color='skyblue')
    plt.title('Distribution of Uncertainty Scores on Test Set')
    plt.xlabel('Uncertainty Score (Mean Std Dev)')
    plt.ylabel('Number of Samples')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.savefig('uncertainty_distribution.png')
    plt.show()

    # 绘制正确/错误预测的不确定性对比图
    correctly_predicted_uncertainty = all_uncertainty_scores[all_true_labels == all_predicted_labels]
    incorrectly_predicted_uncertainty = all_uncertainty_scores[all_true_labels != all_predicted_labels]

    plt.figure(figsize=(12, 6))
    sns.histplot(correctly_predicted_uncertainty, bins=50, kde=True, color='green', label='Correct Predictions')
    sns.histplot(incorrectly_predicted_uncertainty, bins=50, kde=True, color='red', label='Incorrect Predictions')
    plt.title('Uncertainty Distribution: Correct vs. Incorrect Predictions')
    plt.xlabel('Uncertainty Score (Mean Std Dev)')
    plt.ylabel('Number of Samples')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.savefig('uncertainty_correct_vs_incorrect.png')
    plt.show()

    # 统计拒绝机制下的准确率 (示例)
    UNCERTAINTY_THRESHOLD = 0.01 # 拒绝阈值
    accepted_indices = all_uncertainty_scores < UNCERTAINTY_THRESHOLD
    rejected_indices = all_uncertainty_scores >= UNCERTAINTY_THRESHOLD

    accepted_true_labels = all_true_labels[accepted_indices]
    accepted_predicted_labels = all_predicted_labels[accepted_indices]
    
    if len(accepted_true_labels) > 0:
        accuracy_accepted = accuracy_score(accepted_true_labels, accepted_predicted_labels)
        print(f"\n--- 拒绝机制分析 (阈值: {UNCERTAINTY_THRESHOLD}) ---")
        print(f"被接受样本数: {len(accepted_true_labels)} ({len(accepted_true_labels)/len(all_uncertainty_scores):.2%})")
        print(f"被拒绝样本数: {len(rejected_indices)} ({len(rejected_indices)/len(all_uncertainty_scores):.2%})")
        print(f"被接受样本的准确率: {accuracy_accepted:.2%}")
    else:
        print("\n没有样本被接受，请调整不确定性阈值。")

if __name__ == "__main__":
    # 确保安装了绘图库：pip install matplotlib seaborn scikit-learn
    analyze_uncertainty()