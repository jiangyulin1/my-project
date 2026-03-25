import pandas as pd
import numpy as np
import os
from tqdm import tqdm

def generate_multimodal_csv(base_path, split_name):
    """
    base_path: Kaggle数据解压后的根目录，如 'D:/desktop/work/aipaper/data/chest_xray'
    split_name: 'train', 'test', 或 'val'
    """
    data_list = []
    split_path = os.path.join(base_path, split_name)
    
    for label in ['NORMAL', 'PNEUMONIA']:
        class_path = os.path.join(split_path, label)
        if not os.path.exists(class_path): continue
        
        print(f"Processing {split_name} - {label}...")
        for img_name in tqdm(os.listdir(class_path)):
            if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                full_path = os.path.join(split_name, label, img_name)
                
                # --- 模拟临床指标 (核心差异化逻辑) ---
                if label == 'NORMAL':
                    is_pneumonia = 0
                    temp = np.random.normal(36.7, 0.3)      # 正常体温
                    wbc = np.random.normal(7.0, 1.2)       # 正常白细胞 (4-10)
                    crp = np.random.lognormal(0.5, 0.5)    # 正常CRP (低值)
                else:
                    is_pneumonia = 1
                    # 肺炎患者指标通常更高，但加入重叠以增加模型学习难度
                    temp = np.random.normal(38.4, 0.7)      
                    wbc = np.random.normal(13.5, 2.5)      
                    crp = np.random.lognormal(3.5, 0.8)    
                
                data_list.append([full_path, temp, wbc, crp, is_pneumonia])

    df = pd.DataFrame(data_list, columns=['img_path', 'temp', 'wbc', 'crp', 'label'])
    output_file = f'metadata_{split_name}.csv'
    df.to_csv(output_file, index=False)
    print(f"成功保存: {output_file}")

# 执行生成 (请修改为你电脑上的实际解压路径)
if __name__ == "__main__":
    # 假设你把数据解压到了项目下的 data 文件夹
    data_root = "./data/chest_xray" 
    for s in ['train', 'test', 'val']:
        generate_multimodal_csv(data_root, s)