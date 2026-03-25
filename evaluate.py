import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from train_fusion import MultiModalDataset, MultiModalFusionModel
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np

# --- 新增：带不确定性的推理函数 ---
def predict_with_uncertainty(model, img, clinical, iterations=10):
    model.train() # 开启 Dropout
    preds = []
    with torch.no_grad():
        for _ in range(iterations):
            out = torch.softmax(model(img, clinical), dim=1)
            preds.append(out.cpu().numpy())
    preds = np.array(preds)
    return preds.mean(axis=0), preds.std(axis=0).mean(axis=1)

def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    UNCERTAINTY_THRESHOLD = 0.01  # 你之前确定的完美阈值

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    test_set = MultiModalDataset("metadata_test.csv", transform=transform)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False) # 设为1方便逐个计算不确定性

    model = MultiModalFusionModel().to(device)
    model.load_state_dict(torch.load("pneumonia_fusion_model.pth"))

    all_labels = []
    all_preds_full = []      # 全量样本的预测
    accepted_labels = []     # 被接受样本的真实标签
    accepted_preds = []      # 被接受样本的预测结果

    print(f"--- 正在进行最终评估 (阈值: {UNCERTAINTY_THRESHOLD}) ---")
    
    for images, clinical, labels in test_loader:
        images, clinical, labels = images.to(device), clinical.to(device), labels.to(device)
        
        # 使用不确定性推理
        mean_p, uncertainty = predict_with_uncertainty(model, images, clinical)
        pred = np.argmax(mean_p)
        
        all_labels.append(labels.item())
        all_preds_full.append(pred)
        
        # 拒绝机制逻辑
        if uncertainty <= UNCERTAINTY_THRESHOLD:
            accepted_labels.append(labels.item())
            accepted_preds.append(pred)

    # 绘制两张图进行对比
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # 图1：全量样本
    cm_full = confusion_matrix(all_labels, all_preds_full)
    sns.heatmap(cm_full, annot=True, fmt='d', cmap='Reds', ax=ax1,
                xticklabels=['NORMAL', 'PNEUMONIA'], yticklabels=['NORMAL', 'PNEUMONIA'])
    ax1.set_title(f'Original (All {len(all_labels)} Samples)')

    # 图2：拒绝机制后的样本 (对应你的 99.49% 准确率)
    cm_acc = confusion_matrix(accepted_labels, accepted_preds)
    sns.heatmap(cm_acc, annot=True, fmt='d', cmap='Greens', ax=ax2,
                xticklabels=['NORMAL', 'PNEUMONIA'], yticklabels=['NORMAL', 'PNEUMONIA'])
    ax2.set_title(f'With Rejection (Accepted {len(accepted_labels)} Samples)')

    plt.savefig('confusion_matrix_comparison.png', dpi=300)
    print(f"\n✅ 对比混淆矩阵已保存。被接受样本准确率: {np.mean(np.array(accepted_labels)==np.array(accepted_preds)):.2%}")
    plt.show()

if __name__ == "__main__":
    evaluate()