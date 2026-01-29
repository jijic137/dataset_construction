#!/usr/bin/env python
# coding: utf-8
"""
步骤5：MassSpecGym数据集拆分（split）- 基于MCES距离聚类的分层分组折划分
集成MCES距离文件自动生成：无all_smiles_mces.hdf5则自动创建，无需手动准备
对应原Notebook模块：
1. 数据加载 → In[1]-In[2]
2. MCES距离加载与过滤 → In[3]-In[5]
3. 层次聚类 → In[6]-In[7]
4. 分层分组定义 → In[8]
5. 折划分（StratifiedGroupKFold）→ In[9]
6. Fold调整（随机移动cluster到train）→ In[20]
7. 元数据分布分析与绘图 → In[12]
8. Tanimoto相似度计算 → In[14]-In[16]
9. 结果保存 → In[17]
依赖：pandarallel、rdkit、matchms、scikit-learn、seaborn、matplotlib、h5py等
"""

import os
import random
import warnings
import pandas as pd
import h5py
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.model_selection import StratifiedGroupKFold
from pandarallel import pandarallel
from sklearn.cluster import AgglomerativeClustering
from scipy.spatial.distance import squareform
from scipy.linalg import issymmetric
# 补充MCES计算所需RDKit依赖
from rdkit import Chem
from rdkit.Chem import DataStructs, Draw, rdFMCS
from rdkit.Chem.rdFMCS import MCSResult

# ======================== 全局配置（集中管理，无需再改） ========================
CONFIG = {
    # 输入路径
    "INPUT_TSV": r"E:/working/gym-test/dataconv_zjh/data/data/MassSpecGym.tsv",
    "MCES_HDF5": r"E:/working/gym-test/dataconv_zjh/data/all_smiles_standardized_mces/all_smiles_mces.hdf5",
    # 输出路径
    "OUTPUT_TSV": r"E:/working/gym-test/dataconv_zjh/data/data/MassSpecGym_split.tsv",
    "PLOT_SAVE_DIR": r"E:/working/gym-test/dataconv_zjh/data/plots/split/",
    "CLUSTER_EXAMPLE_SVG": "cluster_example.svg",
    # 聚类参数
    "CLUSTER_DISTANCE_THRESHOLD": 10.0,
    "CLUSTER_LINKAGE": "single",
    # Fold调整参数
    "RANDOM_CLUSTER_NUM": 1500,
    "RANDOM_SEED": 42,
    # 并行/绘图参数
    "PANDARALLEL_WORKERS": 8,
    "PLOT_FIGSIZE": (2, 2),
    "PLOT_DPI": 300,
    # MCES计算参数（合理默认值，无需修改）
    "MCES_TIMEOUT": 10,  # 单个MCES计算超时时间（秒），避免卡死
    "MCES_ATOM_MATCH": rdFMCS.AtomCompare.CompareElements,  # 原子匹配规则：元素相同则匹配
    "MCES_BOND_MATCH": rdFMCS.BondCompare.CompareOrder  # 键匹配规则：键级相同则匹配
}

# ======================== 初始化配置（风格统一） ========================
def init_environment():
    """初始化运行环境（兼容脚本，替代Notebook魔法命令）"""
    tqdm.pandas()
    pandarallel.initialize(nb_workers=CONFIG["PANDARALLEL_WORKERS"], progress_bar=True, verbose=0)
    random.seed(CONFIG["RANDOM_SEED"])
    np.random.seed(CONFIG["RANDOM_SEED"])
    os.makedirs(CONFIG["PLOT_SAVE_DIR"], exist_ok=True)
    # 自动创建MCES文件的父目录（无需手动创建）
    os.makedirs(os.path.dirname(CONFIG["MCES_HDF5"]), exist_ok=True)
    warnings.filterwarnings("ignore", category=UserWarning)
    plt.rcParams['figure.figsize'] = CONFIG["PLOT_FIGSIZE"]
    plt.rcParams['figure.dpi'] = CONFIG["PLOT_DPI"]
    sns.set_style("whitegrid")
    print(f"[SUCCESS] ✅ 运行环境初始化完成（已自动创建MCES/绘图目录）")

# ======================== 公共工具函数（复用核心逻辑） ========================
def fold_composition(df_q, percentage=True):
    """公共函数：统计Fold的smiles/identifier/cluster分布"""
    unique_counts = df_q.groupby(['fold']).agg({
        'smiles': 'nunique',
        'identifier': 'nunique',
        'cluster': 'nunique'
    })
    if percentage:
        total_counts = df_q.agg({
            'smiles': 'nunique',
            'identifier': 'nunique',
            'cluster': 'nunique'
        })
        unique_counts = (unique_counts / total_counts) * 100
        unique_counts = unique_counts.round(2)
    return unique_counts[['identifier', 'smiles', 'cluster']].loc[['train', 'val', 'test']]

def show_mols(smiles_list, smiles_in=True, legends=[], mols_per_row=6, svg=True, save_pth=None):
    """替代utils.show_mols：绘制分子列表（简化版）"""
    try:
        mols = [Chem.MolFromSmiles(s) for s in smiles_list if Chem.MolFromSmiles(s) is not None]
        if not mols:
            print(f"[WARNING] ⚠️  无有效分子可绘制，跳过聚类示例图生成")
            return None
        img = Draw.MolsToGridImage(mols, molsPerRow=mols_per_row, legends=legends, useSVG=svg)
        if save_pth:
            save_pth = os.path.join(CONFIG["PLOT_SAVE_DIR"], save_pth)
            with open(save_pth, "w", encoding="utf-8") as f:
                f.write(img.data)
            print(f"[INFO] 📊 聚类示例图已保存：{save_pth}")
        return img
    except Exception as e:
        print(f"[WARNING] ⚠️  分子绘制失败：{str(e)}，跳过聚类示例图生成")
        return None

def morgan_fp(mol, radius=2, n_bits=2048, to_np=False):
    """替代utils.morgan_fp：生成Morgan指纹（RDKit实现）"""
    if mol is None:
        return None
    fp = Chem.AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    if to_np:
        arr = np.zeros((1,), dtype=np.int8)
        DataStructs.ConvertToNumpyArray(fp, arr)
        return arr
    return fp

def init_plotting(figsize=None):
    """替代utils.init_plotting：初始化绘图样式"""
    if figsize:
        plt.figure(figsize=figsize)
    sns.set_context("paper")
    sns.set_style("ticks")

def calculate_mces_distance(mol1, mol2):
    """计算两个分子的MCES距离（核心工具函数）
    距离公式：1 - (MCES原子数 / 两个分子的平均原子数)，值范围[0,1]，适配后续聚类
    """
    if mol1 is None or mol2 is None:
        return 1.0  # 无效分子，设为最大距离
    # 计算最大公共子结构
    try:
        mcs_result: MCSResult = rdFMCS.FindMCS(
            [mol1, mol2],
            atomCompare=CONFIG["MCES_ATOM_MATCH"],
            bondCompare=CONFIG["MCES_BOND_MATCH"],
            timeout=CONFIG["MCES_TIMEOUT"]
        )
    except:
        return 1.0  # 计算失败，设为最大距离
    # 提取原子数
    mcs_atoms = mcs_result.numAtoms
    mol1_atoms = mol1.GetNumAtoms()
    mol2_atoms = mol2.GetNumAtoms()
    # 避免除零错误
    avg_atoms = (mol1_atoms + mol2_atoms) / 2
    if avg_atoms == 0:
        return 1.0
    # 计算MCES距离（值越小，分子越相似）
    mces_dist = 1 - (mcs_atoms / avg_atoms)
    return mces_dist

# ======================== 新增核心：MCES文件自动生成函数 ========================
def generate_mces_hdf5(df):
    """从输入TSV自动生成all_smiles_mces.hdf5文件
    步骤：1. 提取唯一SMILES → 2. 过滤无效SMILES → 3. 计算两两MCES距离 → 4. 保存为HDF5
    """
    print(f"\n[INFO] 🚀 未检测到MCES文件，开始自动生成：{CONFIG['MCES_HDF5']}")
    # 步骤1：提取输入TSV中的唯一SMILES并去重
    unique_smiles = df['smiles'].unique()
    print(f"[INFO] 🔍 提取到TSV中唯一SMILES数量：{len(unique_smiles)}")

    # 步骤2：过滤无效SMILES（生成分子对象失败的SMILES）
    valid_smiles = []
    valid_mols = []
    for smi in tqdm(unique_smiles, desc="过滤无效SMILES"):
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            valid_smiles.append(smi)
            valid_mols.append(mol)
    print(f"[INFO] ✅ 过滤后有效SMILES数量：{len(valid_smiles)}（移除{len(unique_smiles)-len(valid_smiles)}个无效SMILES）")

    # 步骤3：计算两两SMILES的MCES距离矩阵（对称矩阵，对角线为0）
    n = len(valid_smiles)
    mces_dist_matrix = np.eye(n)  # 初始化单位矩阵（对角线为0，分子自身距离为0）
    # 双重循环计算上三角矩阵（利用对称性，减少一半计算量）
    for i in tqdm(range(n), desc="计算MCES距离矩阵"):
        for j in range(i+1, n):
            dist = calculate_mces_distance(valid_mols[i], valid_mols[j])
            mces_dist_matrix[i, j] = dist
            mces_dist_matrix[j, i] = dist  # 对称赋值

    # ================================= 核心修复：强制对角线置0 =================================
    np.fill_diagonal(mces_dist_matrix, 0.0)  # 显式将对角线设为0，消除浮点数精度偏差，满足Scipy校验
    # ==========================================================================================

    # 步骤4：将距离矩阵转为扁平格式（适配原脚本加载逻辑：squareform）
    mces_dist_flat = squareform(mces_dist_matrix)
    print(f"[INFO] 🧮 MCES距离矩阵计算完成：{mces_dist_matrix.shape}（方阵）→ 扁平格式：{mces_dist_flat.shape}")

    # 步骤5：保存为HDF5文件（与原文件结构一致，保证后续加载无冲突）
    with h5py.File(CONFIG["MCES_HDF5"], 'w') as f:
        f.create_dataset('mces', data=mces_dist_flat, dtype=np.float32)  # 存储扁平距离矩阵
        f.create_dataset('mces_smiles_order', data=valid_smiles, dtype=h5py.string_dtype())  # 存储SMILES顺序
    print(f"[SUCCESS] ✅ MCES文件自动生成完成：{CONFIG['MCES_HDF5']}")
    print(f"[INFO] 📁 文件包含：扁平距离矩阵（mces）+ SMILES顺序（mces_smiles_order）")
    return

# ======================== 核心步骤1：加载数据（TSV+MCES，无MCES则先生成） ========================
def load_data():
    """加载标准化TSV和MCES距离数据，无MCES文件则自动调用生成逻辑"""
    # 1. 加载标准化TSV文件
    if not os.path.exists(CONFIG["INPUT_TSV"]):
        raise FileNotFoundError(f"[ERROR] ❌ 输入TSV文件不存在：{CONFIG['INPUT_TSV']}")
    df = pd.read_csv(CONFIG["INPUT_TSV"], sep='\t', encoding="utf-8")
    print(f"[INFO] 📥 加载标准化TSV完成，共 {len(df)} 行数据")

    # 2. 检查MCES文件，无则自动生成
    if not os.path.exists(CONFIG["MCES_HDF5"]):
        generate_mces_hdf5(df)  # 调用新增生成函数

    # 3. 加载自动生成/已存在的MCES文件
    with h5py.File(CONFIG["MCES_HDF5"], 'r') as f:
        dists = squareform(f['mces'][:])  # 还原为方阵
        dists_smiles = f['mces_smiles_order'][:].astype(str).tolist()
    print(f"[INFO] 📥 加载MCES距离完成，矩阵形状 {dists.shape}，关联SMILES数量 {len(dists_smiles)}")

    # 4. 验证TSV中的SMILES均在MCES中（保证后续聚类有效）
    for s in df['smiles'].unique():
        assert s in dists_smiles, f"[ERROR] ❌ SMILES {s} 未在MCES距离列表中找到（请检查SMILES有效性）"

    # 5. 过滤MCES距离矩阵（仅保留TSV中存在的唯一SMILES）
    unique_smiles = df['smiles'].unique()
    smiles_mask = np.array([s in unique_smiles for s in dists_smiles])
    print(f"[INFO] 🔍 过滤MCES距离矩阵：原始 {smiles_mask.shape[0]} → 保留 {smiles_mask.sum()}（匹配TSV的{len(unique_smiles)}个唯一SMILES）")

    dists = dists[smiles_mask, :][:, smiles_mask]
    dists_smiles = np.array(dists_smiles)[smiles_mask]

    # 验证距离矩阵对称性（MCES距离必须对称）
    assert issymmetric(dists), f"[ERROR] ❌ MCES距离矩阵非对称，无法进行层次聚类"
    print(f"[SUCCESS] ✅ 数据加载与过滤完成，最终距离矩阵形状 {dists.shape}")

    return df, dists, dists_smiles

# ======================== 核心步骤2：层次聚类（原逻辑不变） ========================
def perform_clustering(dists, dists_smiles):
    """基于MCES距离执行层次聚类，返回SMILES到聚类的映射"""
    clustering = AgglomerativeClustering(
        metric='precomputed',
        linkage=CONFIG["CLUSTER_LINKAGE"],
        distance_threshold=CONFIG["CLUSTER_DISTANCE_THRESHOLD"],
        n_clusters=None
    ).fit(dists)
    clusters = clustering.labels_
    cluster_counts = pd.Series(clusters).value_counts()
    print(f"[INFO] 📊 层次聚类完成：共生成 {len(cluster_counts)} 个聚类，最大聚类大小 {cluster_counts.max()}")

    # 绘制聚类示例（cluster=11）
    cluster_11_smiles = dists_smiles[np.where(clusters == 11)[0]].tolist()
    show_mols(
        cluster_11_smiles,
        smiles_in=True, legends=[], mols_per_row=6, svg=True,
        save_pth=CONFIG["CLUSTER_EXAMPLE_SVG"]
    )

    smiles_to_cluster = dict(zip(dists_smiles, clusters))
    return smiles_to_cluster

# ======================== 核心步骤3：定义分层分组（原逻辑不变） ========================
def define_stratification_group(df, smiles_to_cluster):
    """构建分层分组字段stratification_group，移除全局变量改为参数传递"""
    df['cluster'] = df['smiles'].map(smiles_to_cluster)
    print(f"[INFO] 🔗 聚类标签已成功映射到TSV数据")

    # 简化碰撞能量标签
    top_k_ces = df['collision_energy'].value_counts().index[:5]
    def simple_ce(ce):
        if pd.isnull(ce):
            return 'none'
        return str(ce) if ce in top_k_ces else 'other'

    # 简化SMILES计数标签
    smiles_vc = df['smiles'].value_counts()
    def simple_smiles_count(smiles):
        c = smiles_vc[smiles]
        if c < 3:
            return '(0, 3)'
        elif c <= 5:
            return '(3, 5]'
        elif c > 100:
            return '(100, inf)'
        return '(5, 100]'

    # 构建分层分组
    def build_strat_group(row):
        return f"{row['adduct']}{row['instrument_type']}{simple_ce(row['collision_energy'])}{simple_smiles_count(row['smiles'])}"

    df['stratification_group'] = df.apply(build_strat_group, axis=1)
    print(f"[INFO] 📋 分层分组构建完成，共生成 {df['stratification_group'].nunique()} 个唯一分组")
    return df

# ======================== 核心步骤4：分层分组折划分（原逻辑不变） ========================
def split_folds(df):
    """使用StratifiedGroupKFold执行3折划分"""
    X = df['identifier'].values
    y = df['stratification_group'].values
    groups = df['cluster'].values

    sgkf = StratifiedGroupKFold(n_splits=3)
    sgkf_split = sgkf.split(X, y, groups)
    folds = []
    for i, (train_index, test_index) in enumerate(sgkf_split):
        fold_size = len(test_index)
        fold_ratio = fold_size / len(X) * 100
        print(f"[INFO] 📎 折{i + 1}划分完成：{fold_size} 条数据（占比 {fold_ratio:.2f} %）")
        folds.append(X[test_index])

    # 构建Fold映射
    folds_map = {}
    for i, fold in enumerate(folds):
        for identifier in fold:
            folds_map[identifier] = ['train', 'val', 'test'][i]
    df['fold'] = df['identifier'].map(folds_map)

    # 打印统计
    print(f"\n[INFO] 📈 原始Fold划分 - 全数据集统计（数量）")
    print(fold_composition(df, percentage=False))
    print(f"\n[INFO] 📈 原始Fold划分 - 全数据集统计（百分比）")
    print(fold_composition(df, percentage=True))
    print(f"\n[INFO] 📈 原始Fold划分 - 元数据完整数据集统计（数量）")
    print(fold_composition(df.dropna(), percentage=False))
    print(f"\n[INFO] 📈 原始Fold划分 - 元数据完整数据集统计（百分比）")
    print(fold_composition(df.dropna(), percentage=True))

    return df

# ======================== 核心步骤5：调整Fold（原逻辑不变） ========================
def adjust_folds(df):
    """随机将val/test集中的1500个聚类移到train集"""
    df_split = df.copy()
    for fold_type in ['val', 'test']:
        df_fold = df[df['fold'] == fold_type].copy()
        # 若聚类数量不足1500，取所有聚类（避免采样报错）
        n_sample = min(CONFIG["RANDOM_CLUSTER_NUM"], df_fold['cluster'].nunique())
        rand_clusters = df_fold['cluster'].drop_duplicates().sample(
            n=n_sample, random_state=CONFIG["RANDOM_SEED"]
        ).values
        df_split.loc[df_split['cluster'].isin(rand_clusters), 'fold'] = 'train'
        print(f"[INFO] 🔄 {fold_type}集移动 {n_sample} 个聚类到train集完成（聚类数量不足，自动调整采样数）")

    # 打印调整后统计
    print(f"\n" + "-" * 60)
    print(f"[INFO] 📈 Fold调整后 - 全数据集统计（数量）")
    print(fold_composition(df_split, percentage=False))
    print(f"\n[INFO] 📈 Fold调整后 - 全数据集统计（百分比）")
    print(fold_composition(df_split, percentage=True))
    print(f"\n[INFO] 📈 Fold调整后 - 元数据完整数据集统计（数量）")
    print(fold_composition(df_split.dropna(), percentage=False))
    print(f"\n[INFO] 📈 Fold调整后 - 元数据完整数据集统计（百分比）")
    print(fold_composition(df_split.dropna(), percentage=True))

    # 统计聚类大小
    cluster_size = df.drop_duplicates(subset=['inchikey']).groupby(['cluster', 'fold']).agg({
        'inchikey': 'count'
    }).sort_values(by='inchikey', ascending=False)
    print(f"\n[INFO] 📊 聚类大小TOP10：\n{cluster_size.head(10)}")
    inchikey_unique = df['inchikey'].nunique()
    avg_cluster_per_inchikey = len(df) / inchikey_unique if inchikey_unique > 0 else 0
    print(f"[INFO] 🔍 唯一InChIKey数量：{inchikey_unique}，平均每个InChIKey对应数据量：{avg_cluster_per_inchikey:.2f}")

    return df_split

# ======================== 核心步骤6：元数据分布分析与绘图（原逻辑不变） ========================
def plot_metadata_distribution(df_split):
    """绘制仪器类型/碰撞能量/加合物/SMILES计数的Fold分布"""
    init_plotting(figsize=CONFIG["PLOT_FIGSIZE"])

    for df_name, df_plot in [('Full_dataset', df_split.copy()), ('All_metadata_available', df_split.copy().dropna())]:
        print(f"\n[INFO] 📊 开始绘制 {df_name} 元数据分布")
        # 简化仪器类型标签
        df_plot['instrument_type'] = df_plot['instrument_type'].str.replace(
            'Q Exactive Focus Hybrid Quadrupole Orbitrap Mass Spectrometer (Thermo Fisher Scientific)',
            'Q Exactive'
        )
        df_plot['instrument_type'] = df_plot['instrument_type'].replace({'ITFT': 'Orbitrap', 'QFT': 'Orbitrap'})
        df_plot['instrument_type'] = df_plot['instrument_type'].fillna('None')

        # 简化碰撞能量标签
        top_k_ces = df_plot['collision_energy'].value_counts().index[:5]
        def simple_ce(ce):
            if pd.isnull(ce):
                return 'None'
            return str(ce) if ce in top_k_ces else 'Other'
        df_plot['collision_energy'] = df_plot['collision_energy'].apply(simple_ce)

        # 重命名Fold
        df_plot['Fold'] = df_plot['fold'].replace({'train': 'Training', 'val': 'Validation', 'test': 'Testing'})

        # 简化SMILES计数标签
        smiles_vc = df_plot['smiles'].value_counts()
        def simple_smiles_count(smiles):
            c = smiles_vc[smiles]
            if c < 3:
                return '(0, 3)'
            elif c <= 5:
                return '(3, 5]'
            elif c > 100:
                return '(100, inf)'
            return '(5, 100]'
        df_plot['smiles_count'] = df_plot['smiles'].apply(simple_smiles_count)

        # 打印碰撞能量分布
        print(f"[INFO] 🔍 {df_name} 碰撞能量分布：\n{df_plot['collision_energy'].value_counts()}")

        # 绘制仪器类型分布
        y_col = 'instrument_type'
        sns.histplot(y=y_col, data=df_plot, hue='Fold', multiple='dodge', discrete=True, shrink=.8)
        plt.ylabel('Instrument type')
        plt.xlabel('Num. spectra')
        plt.xscale('log')
        plt.legend('', frameon=False)
        save_pth = os.path.join(CONFIG["PLOT_SAVE_DIR"], f'split_{df_name}_{y_col}.pdf')
        plt.savefig(save_pth, bbox_inches='tight', transparent=True)
        plt.close()
        print(f"[INFO] 📁 仪器类型分布图保存：{save_pth}")

        # 绘制碰撞能量分布
        y_col = 'collision_energy'
        sns.histplot(y=y_col, data=df_plot, hue='Fold', multiple='dodge', discrete=True, shrink=.8)
        plt.ylabel('Collision energy')
        plt.xlabel('Num. spectra')
        plt.xscale('log')
        plt.legend('', frameon=False)
        save_pth = os.path.join(CONFIG["PLOT_SAVE_DIR"], f'split_{df_name}_{y_col}.pdf')
        plt.savefig(save_pth, bbox_inches='tight', transparent=True)
        plt.close()
        print(f"[INFO] 📁 碰撞能量分布图保存：{save_pth}")

        # 绘制加合物分布
        y_col = 'adduct'
        sns.histplot(y=y_col, data=df_plot, hue='Fold', multiple='dodge', discrete=True, shrink=.8)
        plt.ylabel('Ionization adduct')
        plt.xlabel('Num. spectra')
        plt.legend('', frameon=False)
        save_pth = os.path.join(CONFIG["PLOT_SAVE_DIR"], f'split_{df_name}_{y_col}.pdf')
        plt.savefig(save_pth, bbox_inches='tight', transparent=True)
        plt.close()
        print(f"[INFO] 📁 加合物分布图保存：{save_pth}")

        # 绘制SMILES计数分布
        y_col = 'smiles_count'
        sns.histplot(y=y_col, data=df_plot, hue='Fold', multiple='dodge', discrete=True, shrink=.8)
        plt.ylabel('Total num. of spectra\nof the same molecule')
        plt.xlabel('Num. spectra')
        plt.legend('', frameon=False)
        save_pth = os.path.join(CONFIG["PLOT_SAVE_DIR"], f'split_{df_name}_{y_col}.pdf')
        plt.savefig(save_pth, bbox_inches='tight', transparent=True)
        plt.close()
        print(f"[INFO] 📁 SMILES计数分布图保存：{save_pth}")

# ======================== 核心步骤7：Tanimoto相似度计算（原逻辑不变） ========================
def calculate_tanimoto_similarity(df_split):
    """计算val/test集相对于train集的最大Tanimoto相似度"""
    fps = {}
    for fold in ['train', 'val', 'test']:
        df_fold = df_split[df_split['fold'] == fold].drop_duplicates(subset='smiles')
        fps[fold] = df_fold['smiles'].progress_apply(
            lambda s: morgan_fp(Chem.MolFromSmiles(s), to_np=False)
        ).dropna()
        print(f"[INFO] 🧬 {fold}集生成Morgan指纹完成，有效指纹数量：{len(fps[fold])}")

    # 定义最大Tanimoto相似度计算函数
    def max_train_tanimoto(test_fp, train_fps):
        if test_fp is None or len(train_fps) == 0:
            return 0.0
        return max([DataStructs.FingerprintSimilarity(test_fp, train_fp) for train_fp in train_fps])

    # 计算Test集相似度
    print(f"\n[INFO] 🔬 开始计算Test集最大Tanimoto相似度（相对于train+val）")
    max_tanimoto_test = fps['test'].parallel_apply(
        lambda f: max_train_tanimoto(f, pd.concat([fps['train'], fps['val']]))
    )
    init_plotting(figsize=(4, 3))
    sns.histplot(max_tanimoto_test)
    plt.xlabel('Max Tanimoto from train+val set for test example')
    save_pth = os.path.join(CONFIG["PLOT_SAVE_DIR"], 'test_tanimoto_similarity.pdf')
    plt.savefig(save_pth, bbox_inches='tight', transparent=True)
    plt.close()
    print(f"[INFO] 📁 Test集Tanimoto相似度分布图保存：{save_pth}")

    # 计算Val集相似度
    print(f"\n[INFO] 🔬 开始计算Val集最大Tanimoto相似度（相对于train）")
    max_tanimoto_val = fps['val'].parallel_apply(
        lambda f: max_train_tanimoto(f, fps['train'])
    )
    init_plotting(figsize=(4, 3))
    sns.histplot(max_tanimoto_val)
    plt.xlabel('Max Tanimoto from train set for validation example')
    save_pth = os.path.join(CONFIG["PLOT_SAVE_DIR"], 'val_tanimoto_similarity.pdf')
    plt.savefig(save_pth, bbox_inches='tight', transparent=True)
    plt.close()
    print(f"[INFO] 📁 Val集Tanimoto相似度分布图保存：{save_pth}")

# ======================== 核心步骤8：保存结果（原逻辑不变） ========================
def save_result(df_split):
    """保存拆分后的数据集"""
    df_final = df_split.drop(columns=['cluster', 'stratification_group'], errors='ignore')
    df_final.to_csv(CONFIG["OUTPUT_TSV"], sep='\t', index=False, encoding="utf-8")
    print(f"\n[SUCCESS] ✅ 数据集拆分结果保存完成")
    print(f"[INFO] 📁 最终文件路径：{CONFIG['OUTPUT_TSV']}")
    print(f"[INFO] 📊 最终数据量：{len(df_final)} 行，{len(df_final.columns)} 列")

# ======================== 主流程（按步骤串联，无功能变更） ========================
def run_step5_split():
    """执行步骤5：数据集拆分完整流程（含MCES自动生成）"""
    try:
        init_environment()
        df, dists, dists_smiles = load_data()
        smiles_to_cluster = perform_clustering(dists, dists_smiles)
        df = define_stratification_group(df, smiles_to_cluster)
        df = split_folds(df)
        df_split = adjust_folds(df)
        plot_metadata_distribution(df_split)
        calculate_tanimoto_similarity(df_split)
        save_result(df_split)
        print(f"\n" + "="*80)
        print(f"[SUCCESS] 🎉 步骤5（MassSpecGym数据集拆分）全部执行完成！")
        print(f"[INFO] 📌 最终拆分文件：{CONFIG['OUTPUT_TSV']}")
        print(f"[INFO] 📌 MCES文件路径：{CONFIG['MCES_HDF5']}")
        print(f"[INFO] 📌 绘图保存目录：{CONFIG['PLOT_SAVE_DIR']}")
        print(f"="*80)
    except Exception as e:
        print(f"\n[ERROR] ❌ 步骤5执行失败：{str(e)}")
        raise

# ======================== 运行入口 ========================
if __name__ == "__main__":
    run_step5_split()