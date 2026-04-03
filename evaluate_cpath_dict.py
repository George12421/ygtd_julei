# 综合对比版: C-Path vs PageRank vs NSG (含时间统计表格图)
# 【终极对齐版】适配分段线性因果多字典架构 (Regime-Switching) + 多场景测试集
# 支持自由开关算法、多进程加速、统一测试集并在同一张图上绘制对比曲线

import pandas as pd
import numpy as np
import math
import os
import scipy.io as sio
import glob
import time
import heapq
import networkx as nx
from collections import deque, defaultdict
import matplotlib.pyplot as plt
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import sys
import joblib
import re

# =========================================================================
# 0. 配置区 (算法开关与参数)
# =========================================================================

# 自由开关需要参与对比的算法
ENABLE_ALGORITHMS = {
    'C-Path': True,  # 原论文 Baseline
    'PageRank': False,  # 改进方案一
    'NSG': False  # 改进方案二
}

# 测试的 Top-K 比例列表
K_PERCENT_LIST = [0.10, 0.20, 0.30, 0.40, 0.50, 0.6, 0.7, 0.8, 0.9]
# K_PERCENT_LIST = [0.30]
VISUALIZATION_THRESHOLD = 0.05
MAX_VALIDATION_STAGE = 5  # 14-7  39-5  118-3
CASE_NAME = 'IEEE39'

# NSG 专用参数
NSG_MAX_DEGREE = 1000  # 稀疏化限制
NSG_EXPANSION = 1000  # 最大搜索扩展深度

# 掩码值控制变量列表
MASK_VALUES = [0.3]

# 【修改路径配置】：全面对齐新的聚类字典与优化后的测试集
ROOT_PATH = Path(fr'./data/dc/{CASE_NAME}')
DICT_DIR = ROOT_PATH / 'causal_results_csv_dict'  # 聚类多字典根目录
BASE_PATH_GT = ROOT_PATH / 'test_cascade_data'  # 优化后的多场景测试集 (failure_xxxx / cascade_*.mat)
MODEL_DIR = ROOT_PATH / 'models'  # 聚类模型目录
PLOT_OUTPUT_DIR = ROOT_PATH

PLOT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================================
# 1. 算法核心库 (保持不变)
# =========================================================================

# --- 算法A: C-Path (BFS) ---
def find_all_paths_bfs(adj_matrix, start, end, max_len=3):
    paths = []
    queue = deque([(start, [start])])
    while queue:
        curr_node, path = queue.popleft()
        if len(path) - 1 >= max_len: continue
        neighbors = np.where(adj_matrix[:, curr_node] != 0)[0]
        for neighbor in neighbors:
            if neighbor == end:
                paths.append(path + [neighbor])
            elif neighbor not in path and len(path) < max_len + 1:
                queue.append((neighbor, path + [neighbor]))
    return paths


def calculate_total_effect_dm(B_modified, start_node, end_node, max_len=3):
    all_paths = find_all_paths_bfs(B_modified, start_node, end_node, max_len)
    if not all_paths: return 0.0
    total_effect = 0.0
    for path in all_paths:
        path_score = 1.0
        for i in range(len(path) - 1): path_score *= B_modified[path[i + 1], path[i]]
        total_effect += path_score
    return total_effect


def predict_next_cascade_cpath(B_modified, most_recent_fault, all_failed_lines, k_percent):
    num_lines = B_modified.shape[0]
    candidates = set(range(num_lines)) - all_failed_lines
    if not candidates: return set()
    candidate_scores = {j: calculate_total_effect_dm(B_modified, most_recent_fault, j) for j in candidates}
    total_abs_sum = sum(abs(score) for score in candidate_scores.values())
    final_scores = {j: (abs(score) / total_abs_sum) if total_abs_sum > 0 else 0.0 for j, score in
                    candidate_scores.items()}
    num_to_select = int(math.ceil(k_percent * num_lines))
    return {j for j, _ in sorted(final_scores.items(), key=lambda item: item[1], reverse=True)[:num_to_select]}


# --- 算法B: PageRank ---
def predict_next_cascade_pagerank(B_modified, most_recent_fault, all_failed_lines, k_percent, damping=0.85):
    num_lines = B_modified.shape[0]
    G = nx.from_numpy_array(np.abs(B_modified).T, create_using=nx.DiGraph)
    personalization = dict.fromkeys(G.nodes, 0.0)
    if most_recent_fault in G:
        personalization[most_recent_fault] = 1.0
    else:
        return set()
    try:
        scores = nx.pagerank(G, alpha=damping, personalization=personalization, weight='weight')
    except:
        return set()
    candidates = set(range(num_lines)) - all_failed_lines
    final_scores = {node: score for node, score in scores.items() if node in candidates}
    num_to_select = int(math.ceil(k_percent * num_lines))
    return {j for j, _ in sorted(final_scores.items(), key=lambda item: item[1], reverse=True)[:num_to_select]}


# --- 算法C: NSG ---
def predict_next_cascade_nsg(B_modified, most_recent_fault, all_failed_lines, k_percent, max_degree=20,
                             expansion_depth=200):
    num_lines = B_modified.shape[0]
    A = np.abs(B_modified).T

    def get_top_k_neighbors(node_idx, k):
        if node_idx >= num_lines: return []
        row = A[node_idx]
        non_zero_indices = np.nonzero(row)[0]
        if len(non_zero_indices) == 0: return []
        weights = row[non_zero_indices]
        if len(non_zero_indices) <= k: return [(idx, w) for idx, w in zip(non_zero_indices, weights)]
        top_k_idx_local = np.argpartition(weights, -k)[-k:]
        return [(non_zero_indices[i], weights[i]) for i in top_k_idx_local]

    entry_point = most_recent_fault
    visited, candidate_pool, final_scores = {entry_point}, [], defaultdict(float)
    for neighbor, weight in get_top_k_neighbors(entry_point, max_degree):
        if neighbor not in visited and neighbor not in all_failed_lines:
            heapq.heappush(candidate_pool, (-weight, neighbor))
            visited.add(neighbor)

    expanded_nodes = 0
    while candidate_pool and expanded_nodes < expansion_depth:
        neg_weight, current_node = heapq.heappop(candidate_pool)
        current_weight = -neg_weight
        final_scores[current_node] += current_weight
        expanded_nodes += 1
        for neighbor, edge_weight in get_top_k_neighbors(current_node, max_degree):
            if neighbor not in visited and neighbor not in all_failed_lines:
                heapq.heappush(candidate_pool, (-(current_weight * edge_weight), neighbor))
                visited.add(neighbor)

    candidates = set(range(num_lines)) - all_failed_lines
    for j in candidates:
        if j not in final_scores: final_scores[j] = 0.0
    num_to_select = int(math.ceil(k_percent * num_lines))
    return {j for j, _ in sorted(final_scores.items(), key=lambda item: item[1], reverse=True)[:num_to_select]}


# =========================================================================
# 2. 多工况路由与验证逻辑 (核心重构区)
# =========================================================================

def parse_ground_truth_chain(mat_filepath, initial_fault_index):
    """
    兼容新老版本的测试集结构体解析
    """
    mat_data = sio.loadmat(mat_filepath)

    # 适配新的 seq_data 结构体
    if 'seq_data' in mat_data:
        active_lines_data = mat_data['seq_data']['activeLinesData'][0, 0]
    elif 'activeLinesData' in mat_data:
        active_lines_data = mat_data['activeLinesData']
    else:
        return [initial_fault_index]

    num_stages_M = active_lines_data.shape[1]
    if num_stages_M < 2: return [initial_fault_index]
    active_set = [set(np.where(active_lines_data[:, m] == 1)[0]) for m in range(num_stages_M)]
    gt_chain = [initial_fault_index]
    for m in range(2, num_stages_M):
        failed_lines = active_set[m - 1] - active_set[m]
        if failed_lines:
            gt_chain.append(list(failed_lines)[0])
        else:
            break
    return gt_chain


def load_b_matrix(line_index, cluster_b_dir):
    """
    到指定的聚类字典和掩码路径下加载 B 矩阵
    """
    filepath = os.path.join(cluster_b_dir, f"causal_B_anomaly_F{line_index:04d}.csv")
    if not os.path.exists(filepath):
        # Fallback 容错机制：如果有其他后辍
        found = glob.glob(os.path.join(cluster_b_dir, f"causal_B_anomaly_F{line_index:04d}*.csv"))
        if found:
            filepath = found[0]
        else:
            raise FileNotFoundError(f"Missing B matrix: {filepath}")
    return pd.read_csv(filepath).to_numpy()


def get_modified_b_matrix(fault_chain, cluster_b_dir, num_lines, threshold):
    """
    基于当前序列从对应的聚类文件夹获取 B 矩阵并掩码
    """
    most_recent_fault = fault_chain[-1]
    B_modified = load_b_matrix(most_recent_fault, cluster_b_dir).copy()
    for i in set(fault_chain[:-1]):
        if 0 <= i < num_lines: B_modified[i, :] = 0
    B_modified[np.abs(B_modified) < threshold] = 0.0
    return B_modified, most_recent_fault, set(fault_chain)


def validate_single_sequence(gt_chain, cluster_b_dir, num_lines, k_percent, threshold, max_stage, algo_name):
    if len(gt_chain) < 2: return np.nan, []
    total_pred = correct_pred = 0
    exec_times = []

    for m in range(1, len(gt_chain)):
        if m + 1 > max_stage: break
        try:
            B_mod, most_recent, all_failed = get_modified_b_matrix(gt_chain[:m], cluster_b_dir, num_lines, threshold)

            start_time = time.time()
            if algo_name == 'C-Path':
                predicted_set = predict_next_cascade_cpath(B_mod, most_recent, all_failed, k_percent)
            elif algo_name == 'PageRank':
                predicted_set = predict_next_cascade_pagerank(B_mod, most_recent, all_failed, k_percent)
            elif algo_name == 'NSG':
                predicted_set = predict_next_cascade_nsg(B_mod, most_recent, all_failed, k_percent,
                                                         max_degree=NSG_MAX_DEGREE, expansion_depth=NSG_EXPANSION)

            exec_times.append(time.time() - start_time)

            if gt_chain[m] in predicted_set: correct_pred += 1
            total_pred += 1
        except Exception as e:
            # traceback 或静默跳过
            break

    precision = correct_pred / total_pred if total_pred > 0 else np.nan
    return precision, exec_times


def process_single_file_wrapper(args):
    """ 多进程包装函数 (接收 cluster_name 并动态拼装字典路径) """
    cluster_name, idx, gt_file, k_val, dict_dir, mask_val, n_lines, thresh, mx_stage, algo = args

    # 精准拼装属于该测试序列的 B 矩阵存放目录
    cluster_b_dir = os.path.join(dict_dir, cluster_name, f"mask_{mask_val}")

    gt_chain = parse_ground_truth_chain(gt_file, idx)
    return validate_single_sequence(gt_chain, cluster_b_dir, n_lines, k_val, thresh, mx_stage, algo)


def discover_and_route_gt_files(base_gt_path, kmeans_model):
    """
    扫描多场景目录下的测试集，并根据 (L, R) 分配 cluster 路由
    支持新的扁平化结构：failure_xxxx/cascade_Lxxx_Rxxx_seqYYY.mat
    """
    files = []
    base_path = Path(base_gt_path)
    if not base_path.exists():
        return files

    # 解析文件名的正则 (快速获取 L 和 R)
    pattern = re.compile(r'cascade_L([\dp]+)_R([\dp]+)_seq')

    for fail_dir in base_path.glob('failure_*'):
        if not fail_dir.is_dir(): continue
        try:
            init_fault = int(fail_dir.name.split('_')[1])
        except ValueError:
            continue

        for mat_path in fail_dir.glob('cascade_*.mat'):
            match = pattern.search(mat_path.name)
            if match:
                # 1. 从文件名直接提取宏观变量
                l_val = float(match.group(1).replace('p', '.'))
                r_val = float(match.group(2).replace('p', '.'))
                # 2. 聚类模型判断 (修改这里)
                features = np.array([[l_val, r_val]], dtype=np.float32)
                cluster_id = kmeans_model.predict(features)[0]
                cluster_name = f'cluster_{cluster_id}'
            else:
                # Fallback: 如果文件名没有，从内部结构体去读 (稍慢但鲁棒)
                try:
                    mat_data = sio.loadmat(str(mat_path))
                    seq_data = mat_data['seq_data'][0, 0]
                    l_val = float(seq_data['LoadScale'][0, 0])
                    r_val = float(seq_data['RenewScale'][0, 0])
                    # (修改这里)
                    features = np.array([[l_val, r_val]], dtype=np.float32)
                    cluster_id = kmeans_model.predict(features)[0]
                    cluster_name = f'cluster_{cluster_id}'
                except:
                    cluster_name = 'cluster_0'  # 保底容错

            files.append((cluster_name, init_fault, str(mat_path)))

    # 按 cluster_name 和 initial_fault 排序，保证执行有序性
    return sorted(files, key=lambda x: (x[0], x[1]))


# =========================================================================
# 3. 主程序执行与多曲线、表格绘图
# =========================================================================
if __name__ == "__main__":

    print(f"{'=' * 60}")
    print(f" 初始化 Regime-Switching 动态多工况路由测试框架 ")
    print(f"{'=' * 60}")

    # 1. 加载工况聚类模型
    kmeans_model_path = MODEL_DIR / 'kmeans_regime_model.pkl'
    if not kmeans_model_path.exists():
        print(f"错误: 无法找到聚类模型文件 {kmeans_model_path}。请确保已运行 cluster_data_regimes.py。")
        exit(1)
    kmeans = joblib.load(kmeans_model_path)
    print("[+] 成功加载 KMeans 聚类模型")

    # 2. 规模探测 (随机找一个聚类字典探测维度)
    probe_files = list(DICT_DIR.rglob('causal_B_anomaly_F*.csv'))
    if not probe_files:
        print(f"错误: 在 {DICT_DIR} 下未找到任何 B 矩阵文件。")
        exit(1)
    NUM_LINES = pd.read_csv(probe_files[0]).shape[0]
    print(f"[+] 自动探测电网规模: N={NUM_LINES} 条线路")

    # 3. 扫描并路由 Ground Truth 测试集
    print(f"[+] 正在扫描并路由测试集 (依赖 {BASE_PATH_GT.name})...")
    files_to_validate = discover_and_route_gt_files(BASE_PATH_GT, kmeans)
    if not files_to_validate:
        print(f"错误: 未找到任何有效的多场景级联序列文件。")
        exit(1)
    print(f"[-] 成功扫描到 {len(files_to_validate)} 个跨工况测试序列。")

    max_workers = max(1, multiprocessing.cpu_count() - 4)

    for mask in MASK_VALUES:
        print(f"\n{'=' * 60}")
        print(f" 开始处理掩码值: {mask} (K={min(K_PERCENT_LIST) * 100:.0f}% ~ {max(K_PERCENT_LIST) * 100:.0f}%)")
        print(f"{'=' * 60}")

        all_precisions = {}
        all_time_metrics = {}

        for algo_name, is_enabled in ENABLE_ALGORITHMS.items():
            if not is_enabled: continue

            print(f"\n[启动] 正在测试算法: {algo_name}")
            algo_precisions = []
            algo_all_single_step_times = []
            algo_start_time = time.time()

            for k_val in K_PERCENT_LIST:
                # 组装多进程任务参数：传入 cluster_name 和 dict_dir 进行动态加载
                task_args = [
                    (cluster_name, idx, gt, k_val, str(DICT_DIR), mask, NUM_LINES, VISUALIZATION_THRESHOLD,
                     MAX_VALIDATION_STAGE, algo_name)
                    for cluster_name, idx, gt in files_to_validate
                ]

                valid_scores = []
                completed = 0

                with ProcessPoolExecutor(max_workers=max_workers) as executor:
                    for future in as_completed(
                            [executor.submit(process_single_file_wrapper, arg) for arg in task_args]):
                        completed += 1
                        sys.stdout.write(
                            f"\r  --> K={k_val * 100:2.0f}% | 进度: {completed}/{len(task_args)} ({completed / len(task_args) * 100:.1f}%)")
                        sys.stdout.flush()

                        score, single_step_times = future.result()
                        if not np.isnan(score):
                            valid_scores.append(score)
                            algo_all_single_step_times.extend(single_step_times)

                avg_p = np.mean(valid_scores) if valid_scores else 0.0
                algo_precisions.append(avg_p)
                print(f" | 平均精确度: {avg_p * 100:.2f}%")

            algo_total_time = time.time() - algo_start_time
            avg_single_step_time = np.mean(algo_all_single_step_times) if algo_all_single_step_times else 0.0

            all_precisions[algo_name] = algo_precisions
            all_time_metrics[algo_name] = {
                'avg_single_step': avg_single_step_time,
                'total_exec_time': algo_total_time
            }

        if not all_precisions:
            continue

        # =========================================================================
        # 4. 绘图逻辑 1: 精确度对比柱状图
        # =========================================================================
        print("\n============================================================")
        print(f" 开始绘制掩码值 {mask} 的联合对比柱状图与时间统计表格...")

        plt.rcParams.update({'font.family': 'serif', 'font.size': 14})

        plt.figure(figsize=(10, 7))
        x = np.arange(len(K_PERCENT_LIST))
        width = 0.25

        styles = {
            'C-Path': {'color': '#2ca02c', 'label': 'C-Path (Baseline)'},
            'PageRank': {'color': '#C23531', 'label': 'Personalized PageRank'},
            'NSG': {'color': '#2F4554', 'label': 'NSG Greedy Search'}
        }

        for i, algo_name in enumerate(all_precisions):
            y_values = [p * 100 for p in all_precisions[algo_name]]
            plt.bar(x + i * width, y_values, width, label=styles[algo_name]['label'], color=styles[algo_name]['color'])

            for j, y in enumerate(y_values):
                plt.text(x[j] + i * width, y + 0.5, f'{y:.2f}', ha='center', va='bottom', fontsize=11,
                         color=styles[algo_name]['color'])

        plt.xlabel('Top-K Selection ($\kappa$ %)', fontsize=16, fontweight='bold')
        plt.ylabel('Overall Prediction Precision (%)', fontsize=16, fontweight='bold')
        plt.title(f'Algorithm Comparison on Precision ({CASE_NAME}, Mask={mask})', fontsize=18, fontweight='bold')

        plt.xticks(x + width * (len(all_precisions) - 1) / 2, [int(k * 100) for k in K_PERCENT_LIST])
        all_y = [p * 100 for precisions in all_precisions.values() for p in precisions]
        plt.ylim(max(0, min(all_y) - 5), min(100, max(all_y) + 10))
        plt.grid(True, linestyle='--', alpha=0.6, axis='y')
        plt.legend(loc='upper left', fontsize=12, frameon=True, shadow=True)

        algo_str = "_".join(all_precisions.keys())
        plot_filepath_bar = PLOT_OUTPUT_DIR / f'precision_comparison_{CASE_NAME}_mask_{mask}_multiscenario_{algo_str}.png'
        plt.tight_layout()
        plt.savefig(plot_filepath_bar, dpi=300, bbox_inches='tight')
        plt.show()

        # =========================================================================
        # 5. 绘图逻辑 2: 时间统计表格图
        # =========================================================================
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.axis('tight')
        ax.axis('off')

        table_data = []
        row_labels = []

        for algo_name, metrics in all_time_metrics.items():
            row_labels.append(styles[algo_name]['label'])
            table_data.append([f"{metrics['avg_single_step']:.5f} s", f"{metrics['total_exec_time']:.2f} s"])

        col_labels = ['Avg. Single Step Time', 'Total Execution Time']

        table = ax.table(cellText=table_data,
                         rowLabels=row_labels,
                         colLabels=col_labels,
                         loc='center',
                         cellLoc='center')

        table.auto_set_font_size(False)
        table.set_fontsize(14)
        table.scale(1, 2.5)

        for (row, col), cell in table.get_celld().items():
            if row == 0 or col == -1:
                cell.set_text_props(weight='bold')

        plt.title(f"Computational Efficiency Comparison ({CASE_NAME}, Mask={mask})", fontsize=16, fontweight='bold',
                  pad=20)

        plot_filepath_table = PLOT_OUTPUT_DIR / f'time_table_comparison_{CASE_NAME}_mask_{mask}_multiscenario_{algo_str}.png'
        plt.tight_layout()
        plt.savefig(plot_filepath_table, dpi=300, bbox_inches='tight')
        plt.show()

        print(f"\n掩码值 {mask} 绘图全部完成！")
        print(f" 1. 联合精确度对比图已保存至: {plot_filepath_bar.name}")
        print(f" 2. 时间统计表格图已保存至  : {plot_filepath_table.name}")