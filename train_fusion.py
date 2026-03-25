import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
import pandas as pd
import os
import sys

print("--- 1. 脚本已启动 ---")

class MultiModalDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        if not os.path.exists(csv_file):
            print(f"❌ 错误：找不到 CSV 文件 {csv_file}")
            sys.exit()
        self.data = pd.read_csv(csv_file)
        self.transform = transform
        print(f"--- 已加载数据索引: {csv_file}, 共 {len(self.data)} 条记录 ---")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        try:
            img_path = self.data.iloc[idx, 0]
            # 兼容绝对路径和相对路径
            if not os.path.isabs(img_path):
                img_path = os.path.join("data/chest_xray", img_path)
            
            image = Image.open(img_path).convert('RGB')
            clinical_data = self.data.iloc[idx, 1:4].values.astype('float32')
            clinical_tensor = torch.tensor(clinical_data)
            label = int(self.data.iloc[idx, 4])
            
            if self.transform:
                image = self.transform(image)
            return image, clinical_tensor, label
        except Exception as e:
            print(f"❌ 读取数据出错 (索引 {idx}): {e}")
            return torch.zeros(3, 224, 224), torch.zeros(3), 0

class MultiModalFusionModel(nn.Module):
    def __init__(self):
        super(MultiModalFusionModel, self).__init__()
        print("--- 2. 正在初始化模型 (ResNet50) ---")
        self.cnn_branch = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        self.cnn_branch.fc = nn.Identity()
        self.mlp_branch = nn.Sequential(
            nn.Linear(3, 16), nn.ReLU(),
            nn.Linear(16, 32), nn.ReLU()
        )
        self.classifier = nn.Sequential(
            nn.Linear(2048 + 32, 512), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 2)
        )

    def forward(self, img, clinical):
        feat_img = self.cnn_branch(img)
        feat_clinical = self.mlp_branch(clinical)
        combined = torch.cat((feat_img, feat_clinical), dim=1)
        return self.classifier(combined)

def train():
    print("--- 3. 进入训练配置阶段 ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- 当前使用设备: {device} (如果是 cpu，说明 GPU 没调起来) ---")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    train_set = MultiModalDataset("metadata_train.csv", transform=transform)
    train_loader = DataLoader(train_set, batch_size=32, shuffle=True)

    model = MultiModalFusionModel().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001)

    print("--- 4. 开始 Epoch 循环 ---")
    for epoch in range(5):
        model.train()
        total_loss = 0
        for i, (images, clinical, labels) in enumerate(train_loader):
            images, clinical, labels = images.to(device), clinical.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images, clinical)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            if (i+1) % 5 == 0:
                print(f"Epoch [{epoch+1}/5], Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}")

    print("--- 5. 训练圆满结束 ---")
    torch.save(model.state_dict(), "pneumonia_fusion_model.pth")

if __name__ == "__main__":
    train()