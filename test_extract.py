"""
D3plot 固体单元应变 MPS 提取
用法: python test_extract.py
"""
import os
import numpy as np
import pandas as pd
from lasso.dyna import D3plot, ArrayType, FilterType
from Tools import calculate_MPStrain

ROOT_DIR = r'E:\new_1-72'
IDS = [1600000, 1600005, 1600001, 1600002, 1000000, 1000005, 1000001, 1000002]


def collect_d3plot_files(root_dir):
    """遍历两级目录，收集所有d3plot文件路径"""
    first_level_dirs = sorted([
        d for d in os.listdir(root_dir)
        if os.path.isdir(os.path.join(root_dir, d))
    ])
    print(f"找到 {len(first_level_dirs)} 个一级文件夹")

    d3plot_files = []
    for group_dir in first_level_dirs:
        group_path = os.path.join(root_dir, group_dir)
        second_level_dirs = sorted([
            d for d in os.listdir(group_path)
            if os.path.isdir(os.path.join(group_path, d))
        ])
        for case_dir in second_level_dirs:
            case_path = os.path.join(group_path, case_dir)
            d3plot_path = os.path.join(case_path, 'd3plot')
            if os.path.isfile(d3plot_path):
                d3plot_files.append({
                    'group': group_dir,
                    'case': case_dir,
                    'path': d3plot_path,
                })
            else:
                print(f"  警告：{group_dir}/{case_dir} 中未找到 d3plot 文件")

    return d3plot_files


def extract_MPStrain_multi_percent(d3plot_path, ids, percents):
    """加载d3plot一次，提取多个百分位的MPStrain值

    Args:
        d3plot_path: d3plot文件路径
        ids: part ID列表
        percents: 百分位列表，如 [0.95, 0.99, 1.0]

    Returns:
        dict: {percent: array_of_max_per_rib}
    """
    new_path = os.path.dirname(d3plot_path)
    n_rib = len(ids)
    results = {}

    print(f'正在提取：{d3plot_path}')

    # 只加载需要的应变数组，节省内存
    d3_file = D3plot(d3plot_path,
                     state_array_filter=[ArrayType.element_solid_strain])
    element_strains = d3_file.arrays[ArrayType.element_solid_strain]
    n_frames = element_strains.shape[0]

    principle_percent_strain_histories = {p: [] for p in percents}

    for pid in ids:
        mask = d3_file.get_part_filter(FilterType.SOLID, pid)
        n_elem = mask.sum()
        if n_elem == 0:
            print(f'  Part {pid}: 0个固体单元，跳过')
            continue

        element_strain = element_strains[:, mask]
        print(f'  Part {pid}: {n_elem}个固体单元')

        for i in range(n_frames):
            # 将所有层/积分点的应变展平为 (N, 6)
            state_strain = element_strain[i].reshape(-1, 6)

            principle_strain_state = []
            for row in state_strain:
                result, MIN = calculate_MPStrain(*row)
                if np.isfinite(result):
                    principle_strain_state.append(result)
                if np.isfinite(MIN):
                    principle_strain_state.append(abs(MIN))

            if not principle_strain_state:
                print(f'  警告: pid={pid}, frame={i+1} 没有匹配到固体单元，已跳过')
                continue

            principle_strain_state.sort()
            n_total = len(principle_strain_state)

            for p in percents:
                idx = min(round(n_total * p), n_total - 1)
                principle_percent_strain_histories[p].append(principle_strain_state[idx])

    if not principle_percent_strain_histories.get(percents[0], []):
        raise ValueError(f'所有传入的ids均未匹配到任何固体单元: {ids}')

    for p in percents:
        save_data = np.array(principle_percent_strain_histories[p]).reshape(n_rib, n_frames)
        temp = np.empty((n_rib + 1, n_frames), dtype=object)
        for i in range(n_frames):
            temp[0, i] = f'frame{i+1}'
        temp[1:, :] = save_data
        save_path = os.path.join(new_path, f'every_state_RIB_{p*100:.0f}%strain.csv')
        np.savetxt(save_path, temp, delimiter=",", fmt='%s')
        results[p] = np.max(save_data, axis=1)

    return results


def main():
    all_cases = collect_d3plot_files(ROOT_DIR)
    total = len(all_cases)
    print(f"共找到 {total} 个包含 d3plot 的 case\n")
    if total == 0:
        return

    PERCENTS = [0.95, 0.99, 1.0]
    summary_rows = []

    for idx, info in enumerate(all_cases, 1):
        group, case, d3_path = info['group'], info['case'], info['path']
        print(f"[{idx:>4d}/{total}] {group}/{case}")

        try:
            strain_results = extract_MPStrain_multi_percent(d3_path, IDS, PERCENTS)
            max_95 = max(strain_results[0.95])
            max_99 = max(strain_results[0.99])
            max_100 = max(strain_results[1.0])
            print(f"  MPStrain_95%  max: {max_95:.6f}")
            print(f"  MPStrain_99%  max: {max_99:.6f}")
            print(f"  MPStrain_100% max: {max_100:.6f}")
            summary_rows.append({
                'group': group,
                'case': case,
                'MPStrain_95%_max': max_95,
                'MPStrain_99%_max': max_99,
                'MPStrain_100%_max': max_100,
            })
        except Exception as e:
            print(f"  MPStrain 失败: {e}")

    if summary_rows:
        summary_path = os.path.join(ROOT_DIR, 'MPStrain_summary.csv')
        pd.DataFrame(summary_rows).to_csv(summary_path, index=False, encoding='utf-8-sig')
        print(f"\n汇总结果已保存至: {summary_path}")


if __name__ == '__main__':
    main()
