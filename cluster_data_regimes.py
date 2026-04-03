import os
import sys

# 【核心修复】：强制限制底层计算库的线程数，解决 Windows 下 KMeans 卡死/死锁的问题
# 注意：这几行必须放在 import sklearn 和 numpy 之前！
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
from pathlib import Path
from sklearn.cluster import KMeans
import joblib

# --- 配置区 ---
CASE_NAME = 'IEEE14'
ROOT_PATH = Path('D:/xuexi/dianwangjilian/yinguoyuce/ieee_4')  # 根据实际路径修改
INPUT_DIR = ROOT_PATH / f'data/dc/{CASE_NAME}/anomaly_data_npz'
OUTPUT_DIR = ROOT_PATH / f'data/dc/{CASE_NAME}/anomaly_data_npz_clustered'
MODEL_OUTPUT_DIR = ROOT_PATH / f'data/dc/{CASE_NAME}/models'

# 设置要划分的工况数量
K_CLUSTERS = 5


def perform_clustering():
    print(f"--- 开始对 LHS 样本进行 {K_CLUSTERS} 分类聚类 ---")

    npz_files = sorted(INPUT_DIR.glob('anomaly_F*.npz'))
    if not npz_files:
        print(f"错误: 在 {INPUT_DIR} 未找到 .npz 文件。", file=sys.stderr)
        return

    # 1. 提取用于聚类的特征
    print(f"正在读取 {npz_files[0].name} 获取全局工况特征(Load & Renew Scales)...")
    data0 = np.load(npz_files[0])
    l_scales = data0['loadScales']
    r_scales = data0['renewScales']

    # 组合为特征矩阵 [N_samples, 2]
    features = np.column_stack((l_scales, r_scales))

    # 【排查项】：打印一下特征矩阵的维度，看看样本量是不是大得离谱
    print(f"[-] 准备聚类的数据量为: {features.shape[0]} 个样本，{features.shape[1]} 个特征。")

    # 2. 训练聚类模型
    print("正在训练 KMeans 聚类模型 (已限制单线程避免死锁)...")
    # 显式指定 n_init='auto' 或者 10，避免新版 sklearn 的警告引发额外的 IO 延迟
    kmeans = KMeans(n_clusters=K_CLUSTERS, random_state=42, n_init=10)
    labels = kmeans.fit_predict(features)

    # 保存模型，以供预测(Test)阶段使用
    MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_OUTPUT_DIR / 'kmeans_regime_model.pkl'
    joblib.dump(kmeans, model_path)
    print(f"聚类模型已保存至: {model_path}")

    # 3. 将原有的每个 .npz 文件按聚类结果拆分
    print("开始拆分并保存数据集...")
    for npz_file in npz_files:
        data = np.load(npz_file)
        anomaly_matrix = data['anomalyMatrix']  # 形状: [N_lines, N_samples]

        for k in range(K_CLUSTERS):
            cluster_dir = OUTPUT_DIR / f'cluster_{k}'
            cluster_dir.mkdir(parents=True, exist_ok=True)

            # 找出属于第 k 类的样本索引
            idx_k = np.where(labels == k)[0]

            # 切片
            anomaly_k = anomaly_matrix[:, idx_k]
            l_scales_k = l_scales[idx_k]
            r_scales_k = r_scales[idx_k]

            # 重新保存为子集
            out_path = cluster_dir / npz_file.name
            np.savez_compressed(
                out_path,
                anomalyMatrix=anomaly_k,
                loadScales=l_scales_k,
                renewScales=r_scales_k
            )

    print(f"--- 拆分完毕！已生成 {K_CLUSTERS} 个聚类子文件夹，存放在: {OUTPUT_DIR.name} ---")


if __name__ == "__main__":
    perform_clustering()