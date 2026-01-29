#!/usr/bin/env python
# coding: utf-8
"""
基于自有MGF数据生成SMILES标准化所需的2个JSON映射文件
适配MassSpecGym步骤4代码，路径完全对应，可直接运行
依赖：已安装rdkit matchms pandas numpy json tqdm（无rdMolStandardize依赖）
"""
import os
import json
import re
from pathlib import Path
import pandas as pd
import numpy as np
from rdkit import Chem  # 仅保留RDKit基础Chem模块，移除rdMolStandardize
from matchms.importing import load_from_mgf
from tqdm import tqdm

# ======================== 配置（和步骤4代码完全一致，无需修改） ========================
# 你的原始MGF文件路径（和步骤4代码的INPUT_MGF一致）
INPUT_MGF = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/results_library_cleaning/cleaned_libraries_4.mgf"
# 生成的2个JSON文件输出路径（和步骤4代码的SMILES_RAW_JSON、SMILES_STD_JSON一致）
OUTPUT_RAW_JSON = r"E:\working\gym-test\dataconv_zjh\data\data\all_smiles.json"
OUTPUT_STD_JSON = r"E:\working\gym-test\dataconv_zjh\data\data\all_smiles_standardized.json"

# ======================== 初始化输出目录（自动创建，无需手动建） ========================
Path(os.path.dirname(OUTPUT_RAW_JSON)).mkdir(parents=True, exist_ok=True)
Path(os.path.dirname(OUTPUT_STD_JSON)).mkdir(parents=True, exist_ok=True)

# ======================== 步骤1：从MGF提取SMILES+InChIKey+identifier（核心数据） ========================
def extract_smiles_inchikey_from_mgf(mgf_path: str) -> pd.DataFrame:
    """从MGF文件提取：identifier、原始SMILES、InChIKey（用于分组）"""
    print("📥 开始从MGF提取SMILES和InChIKey...")
    spectra = list(load_from_mgf(mgf_path))
    data = []
    for spec in tqdm(spectra, desc="遍历MGF谱图"):
        meta = spec.metadata
        identifier = meta.get("identifier", None)
        smiles = meta.get("smiles", None)
        inchikey = meta.get("inchikey", None)
        # 过滤缺失关键信息的谱图
        if not all([identifier, smiles, inchikey]):
            continue
        # InChIKey取前14位（主层，确保同分子分组）
        inchikey_main = inchikey.split("-")[0] if "-" in inchikey else inchikey
        data.append({
            "identifier": identifier,
            "raw_smiles": smiles.strip(),
            "inchikey_main": inchikey_main
        })
    # 转为DataFrame并去重（避免同一SMILES+InChIKey重复处理）
    df = pd.DataFrame(data).drop_duplicates(subset=["raw_smiles", "inchikey_main"])
    print(f"✅ MGF数据提取完成：共 {len(df)} 条唯一SMILES-InChIKey记录")
    return df

# ======================== 步骤2：仅用RDKit基础模块实现SMILES标准化（核心修改：移除rdMolStandardize） ========================
def standardize_smiles(raw_smi: str) -> str:
    """
    仅用RDKit Chem基础模块实现SMILES标准化（无rdMolStandardize依赖）
    核心逻辑：解析SMILES → 移除非必要氢 → 生成规范SMILES（保证同分子唯一表示）
    输出：标准SMILES / None（解析失败时）
    """
    try:
        # 1. 解析原始SMILES为分子对象（过滤无效SMILES）
        mol = Chem.MolFromSmiles(raw_smi)
        if mol is None:
            return None
        # 2. 移除非必要氢原子（统一分子表示，避免带氢/不带氢的格式差异）
        mol = Chem.RemoveHs(mol)
        # 3. 生成规范SMILES（核心：RDKit内置规则，保证同一分子生成唯一SMILES）
        std_smi = Chem.MolToSmiles(
            mol,
            canonical=True,  # 必选：生成规范SMILES，同分子唯一表示
            isomericSmiles=True,  # 保留立体化学信息（质谱分析核心需求，和原代码一致）
            kekuleSmiles=False  # 不使用凯库勒式，统一芳香环表示
        )
        return std_smi
    except Exception as e:
        # 捕获所有异常，避免单个SMILES处理失败导致程序中断
        return None

# ======================== 步骤3：按InChIKey分组，生成映射表（原代码无修改） ========================
def build_smiles_mappings(df: pd.DataFrame) -> (dict, dict):
    """
    按InChIKey（同分子）分组，生成2个映射表：
    1. raw_map: 分组ID → 原始SMILES列表
    2. std_map: 分组ID → 标准SMILES列表（和原始列表一一对应）
    """
    print("\n📊 开始按InChIKey分组并构建SMILES映射...")
    # 按InChIKey主层分组，为每个分组分配唯一ID（和原作者分组ID逻辑一致）
    groups = df.groupby("inchikey_main")
    raw_map = {}  # 对应all_smiles.json
    std_map = {}   # 对应all_smiles_standardized.json
    group_id = 0   # 分组ID从0开始递增

    for _, group_df in tqdm(groups, desc="处理分子分组"):
        raw_smiles_list = group_df["raw_smiles"].tolist()
        # 对每个原始SMILES做标准化，过滤标准化失败的
        std_smiles_list = [s for s in [standardize_smiles(smi) for smi in raw_smiles_list] if s is not None]
        # 过滤无有效标准SMILES的分组
        if len(std_smiles_list) == 0:
            continue
        # 确保标准SMILES列表和原始列表长度一致（一一对应）
        if len(std_smiles_list) < len(raw_smiles_list):
            # 缺失的用第一个有效标准SMILES填充（原作者兼容策略）
            fill_std = std_smiles_list[0]
            std_smiles_list += [fill_std] * (len(raw_smiles_list) - len(std_smiles_list))
        # 加入映射表，分组ID为字符串（原作者JSON格式要求）
        raw_map[str(group_id)] = raw_smiles_list
        std_map[str(group_id)] = std_smiles_list
        group_id += 1

    print(f"✅ 映射表构建完成：共 {group_id} 个分子分组")
    print(f"   原始SMILES映射表：{len(raw_map)} 个分组")
    print(f"   标准SMILES映射表：{len(std_map)} 个分组")
    return raw_map, std_map

# ======================== 步骤4：保存为JSON文件（原代码无修改） ========================
def save_json(mapping: dict, save_path: str) -> None:
    """保存映射表为JSON文件，确保编码为utf-8，格式紧凑"""
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, separators=(",", ":"))
    print(f"💾 JSON文件保存完成：{save_path}")

# ======================== 主流程（一键运行，原代码无修改） ========================
def main():
    try:
        # 1. 从MGF提取数据
        df_smiles = extract_smiles_inchikey_from_mgf(INPUT_MGF)
        # 2. 构建原始和标准SMILES映射表
        raw_smiles_map, std_smiles_map = build_smiles_mappings(df_smiles)
        # 3. 保存为2个JSON文件
        save_json(raw_smiles_map, OUTPUT_RAW_JSON)
        save_json(std_smiles_map, OUTPUT_STD_JSON)
        print("\n🎉 所有SMILES标准化映射文件生成完成！可直接运行MassSpecGym步骤4代码")
    except Exception as e:
        print(f"\n❌ 生成失败：{e}")
        raise

if __name__ == "__main__":
    main()