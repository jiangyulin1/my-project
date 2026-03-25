import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
import os

def perform_statistical_analysis():
    # 1. 加载数据
    train_df = pd.read_csv("metadata_train.csv")
    test_df = pd.read_csv("metadata_test.csv")
    df = pd.concat([train_df, test_df])
    
    print(f"✅ 成功加载数据。检测到列名: {df.columns.tolist()}")

    # 2. 定义匹配你文件的列名
    label_col = 'label'
    metrics_cols = ['temp', 'wbc', 'crp'] # 对应 体温, 白细胞, C反应蛋白
    
    # 建立中文映射，方便理解结果
    col_map = {'temp': 'Temperature (°C)', 'wbc': 'WBC Count', 'crp': 'CRP Level'}

    print("\n" + "="*50)
    print("--- 1. 基础描述性统计 (均值 ± 标准差) ---")
    summary = df.groupby(label_col)[metrics_cols].agg(['mean', 'std']).round(2)
    print(summary)

    print("\n" + "="*50)
    print("--- 2. 正态性检验 (Shapiro-Wilk Test) ---")
    for col in metrics_cols:
        stat, p = stats.shapiro(df[col].dropna())
        res = "符合正态分布" if p > 0.05 else "不符合正态分布"
        print(f"{col_map[col]:<18}: p={p:.3e} ({res})")

    print("\n" + "="*50)
    print("--- 3. 独立样本 t 检验 (验证特征显著性) ---")
    for col in metrics_cols:
        g0 = df[df[label_col] == 0][col]
        g1 = df[df[label_col] == 1][col]
        t_stat, p_val = stats.ttest_ind(g0, g1, nan_policy='omit')
        res = "✅ 有显著差异" if p_val < 0.05 else "❌ 无显著差异"
        print(f"{col_map[col]:<18}: t={t_stat:.3f}, p={p_val:.3e} ({res})")

    # 4. 绘图
    plt.figure(figsize=(15, 5))
    for i, col in enumerate(metrics_cols):
        plt.subplot(1, 3, i+1)
        sns.boxplot(x=label_col, y=col, data=df, palette="husl")
        plt.title(f'Distribution of {col_map[col]}')
        plt.xlabel('Diagnosis (0:Normal, 1:Pneumonia)')
    
    plt.tight_layout()
    plt.savefig('clinical_stats_report.png', dpi=300)
    print("\n" + "="*50)
    print(f"✅ 分析完成！请查看保存的图表: clinical_stats_report.png")
    plt.show()

if __name__ == "__main__":
    perform_statistical_analysis()