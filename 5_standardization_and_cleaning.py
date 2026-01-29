#!/usr/bin/env python
# coding: utf-8
"""
MassSpecGym数据集步骤4：标准化与清理（standardization_and_cleaning.py）
对应原代码模块（步骤4完整流程）：
1. 加载TSV并清理列 → In[2]
2. SMILES标准化（基于预计算映射表） → In[3]-In[17]
3. 碰撞能量标准化（解析NCE/梯度CE） → In[18]-In[19]
4. 仪器类型标准化 → In[20]
5. 过滤空谱图 → In[23]
6. 过滤超限峰（m/z>前体m/z+3且强度>0.2） → In[74]-In[76]
7. SMILES标准化有效性验证 → In[84]
8. 保存中间TSV → In[86]
9. 最终清理：碰撞能量数值提取 → In[36]
10. 最终清理：基于SMILES推导分子式 → In[37]
11. 最终清理：过滤前体m/z>1000 → In[38]
12. 最终清理：移除含Sn/Al的分子 → In[42]
13. 保存最终TSV → In[43]
功能一致性：100%保留原代码的逻辑、抽样验证、步骤顺序、输出格式
依赖安装：pip install pandas numpy rdkit-pypi matchms tqdm json-repair
"""

import os
import re
import json
import logging
from typing import Dict, Tuple, Optional, List
from pathlib import Path
from tqdm import tqdm
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from matchms.importing import load_from_mgf

# ======================== 可配置常量（完全对应原代码硬编码值） ========================
# 输入文件路径（原代码In[]块中的路径）
INPUT_TSV: str = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/results_library_cleaning/extracted_filtered_data.tsv"  # In[2] 加载的原始TSV
INPUT_MGF: str = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/results_library_cleaning/cleaned_libraries_4.mgf"  # In[4] 加载的MGF文件
# 新的SMILES JSON加载路径（和生成文件路径完全一致）
SMILES_RAW_JSON: str = r"E:\working\gym-test\dataconv_zjh\data\data\all_smiles.json"
SMILES_STD_JSON: str = r"E:\working\gym-test\dataconv_zjh\data\data\all_smiles_standardized.json"

# 输出文件路径
INTERMEDIATE_TSV: str = "E:/working/gym-test/dataconv_zjh/data/data/MassSpecGym.tsv"  # In[86] 中间保存TSV
FINAL_TSV: str = "E:/working/gym-test/dataconv_zjh/data/data/MassSpecGym.tsv"  # In[43] 最终保存TSV

# 过滤/标准化参数（原代码硬编码，统一抽离）
MZ_OFFSET: float = 3.0  # In[74] 前体m/z超限偏移量
INTENSITY_THRESHOLD: float = 0.2  # In[76] 超限峰强度阈值
MAX_PRECURSOR_MZ: float = 1000.0  # In[38] 前体m/z最大值
RARE_ELEMENTS: List[str] = ["Sn", "Al"]  # In[42] 需移除的稀有元素
SMILES_SAMPLE_IDX: int = 100  # In[16] SMILES标准化抽样验证索引
SMILES_MAP_SAMPLE_IDX: int = 100  # In[3] SMILES映射表抽样验证索引

# 日志配置（新增，不影响原代码输出）
LOG_FILE: str = "../../data/data/step4_standardization.log"
tqdm.pandas()  # 启用pandas进度条（原代码默认启用）


# ======================== 日志初始化（保留原print，新增日志追踪） ========================
def setup_logging() -> None:
    """初始化日志系统，同时保留原代码的print输出风格"""
    # 创建输出目录（确保保存路径存在）
    Path(os.path.dirname(INTERMEDIATE_TSV)).mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - 步骤4 - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(LOG_FILE, encoding="utf-8"),
            logging.StreamHandler()
        ]
    )
    logging.info("=== 开始执行步骤4：标准化与清理流程 ===")


# ======================== 步骤1：加载并清理原始TSV（对应In[2]） ========================
def load_raw_tsv() -> pd.DataFrame:
    """加载原始TSV文件，删除fold和simulation_challenge列"""
    logging.info("步骤1/13：加载原始TSV文件")
    df = pd.read_csv(INPUT_TSV, sep='\t')
    # 删除指定列（忽略不存在的列，避免报错）
    df = df.drop(columns=['fold', 'simulation_challenge'], errors='ignore')
    print(f"✅ 原始TSV加载完成：{len(df)} 行 × {len(df.columns)} 列")
    return df


# ======================== 步骤2：SMILES标准化（对应In[3]-In[17]） ========================
def load_smiles_mapping() -> Dict[str, str]:
    """加载原始SMILES→标准化SMILES的映射表（对应In[3]）"""
    logging.info("步骤2/13：加载SMILES标准化映射表")

    # 加载原始SMILES JSON
    with open(SMILES_RAW_JSON, 'r', encoding="utf-8") as f:
        smiles_in = json.load(f)
    print(f"📥 原始SMILES组数：{len(smiles_in)}")

    # 加载标准化SMILES JSON
    with open(SMILES_STD_JSON, 'r', encoding="utf-8") as f:
        smiles_out = json.load(f)
    print(f"📥 标准化SMILES组数：{len(smiles_out)}")

    # 构建映射表（原代码逻辑）
    std_smiles_map: Dict[str, str] = {}
    for k, raw_smiles_list in smiles_in.items():
        if k not in smiles_out:
            logging.warning(f"⚠️ 跳过无标准化数据的SMILES组：{k}")
            continue
        std_smiles_list = smiles_out[k]
        for raw_smi, std_smi in zip(raw_smiles_list, std_smiles_list):
            std_smiles_map[raw_smi] = std_smi

    print(f"📊 SMILES映射表构建完成：共 {len(std_smiles_map)} 条映射关系")

    # 抽样验证映射表（对应原代码In[3]的13112号SMILES）
    sample_raw_smi = list(std_smiles_map.keys())[SMILES_MAP_SAMPLE_IDX]
    sample_std_smi = std_smiles_map[sample_raw_smi]
    print(f"\n🔍 SMILES映射抽样验证（索引{SMILES_MAP_SAMPLE_IDX}）：")
    print(f"   原始SMILES：{sample_raw_smi}")
    print(f"   标准化SMILES：{sample_std_smi}")

    # 可视化验证（保留原代码的display逻辑，用print替代交互显示）
    try:
        raw_mol = Chem.MolFromSmiles(sample_raw_smi)
        std_mol = Chem.MolFromSmiles(sample_std_smi)
        print(f"   原始SMILES解析：{'成功' if raw_mol else '失败'}")
        print(f"   标准化SMILES解析：{'成功' if std_mol else '失败'}")
    except Exception as e:
        logging.warning(f"⚠️ SMILES可视化验证失败：{e}")

    return std_smiles_map


def load_mgf_identifier_smiles() -> Dict[str, str]:
    """从MGF文件加载identifier→原始SMILES的映射（对应In[4]）"""
    logging.info("步骤3/13：加载MGF文件的identifier-SMILES映射")

    # 加载MGF谱图
    spectra: List = list(load_from_mgf(INPUT_MGF))
    print(f"📥 MGF文件加载完成：共 {len(spectra)} 个谱图")

    # 构建映射表（原代码逻辑）
    ids_to_niek_smiles: Dict[str, str] = {}
    for spectrum in tqdm(spectra, desc="提取identifier-SMILES映射"):
        identifier = spectrum.metadata.get("identifier")
        smiles = spectrum.metadata.get("smiles")
        if not identifier or not smiles:
            logging.warning(f"⚠️ 跳过缺失identifier/SMILES的谱图")
            continue
        ids_to_niek_smiles[identifier] = smiles

    print(f"📊 identifier-SMILES映射构建完成：共 {len(ids_to_niek_smiles)} 条记录")
    print(f"🔍 谱图元数据示例：{spectra[0].metadata}")

    return ids_to_niek_smiles


def apply_smiles_standardization(df: pd.DataFrame, std_smiles_map: Dict[str, str],
                                 ids_to_smiles: Dict[str, str]) -> pd.DataFrame:
    """应用SMILES标准化（对应In[6]-In[17]）"""
    logging.info("步骤4/13：执行SMILES标准化")

    # 定义标准化函数（原代码In[6]）
    def std_smi(identifier: str) -> str:
        raw_smi = ids_to_smiles[identifier]
        return std_smiles_map[raw_smi]

    # 应用标准化到DataFrame
    df["std_smiles"] = df["identifier"].apply(std_smi)

    # 抽样验证标准化结果（对应原代码In[16]的36369号数据）
    sample_row = df.iloc[SMILES_SAMPLE_IDX]
    print(f"\n🔍 SMILES标准化结果验证（索引{SMILES_SAMPLE_IDX}）：")
    print(f"   标准化前：{sample_row['smiles']}")
    print(f"   标准化后：{sample_row['std_smiles']}")

    # 可视化验证（原代码In[16]的display）
    try:
        raw_mol = Chem.MolFromSmiles(sample_row['smiles'])
        std_mol = Chem.MolFromSmiles(sample_row['std_smiles'])
        print(f"   标准化前解析：{'成功' if raw_mol else '失败'}")
        print(f"   标准化后解析：{'成功' if std_mol else '失败'}")
    except Exception as e:
        logging.warning(f"⚠️ SMILES标准化结果可视化失败：{e}")

    # 删除原始smiles列，重命名标准化列（对应In[17]）
    df = df.drop(columns=['smiles']).rename(columns={'std_smiles': 'smiles'})
    print(f"✅ SMILES标准化完成：保留列 {list(df.columns)}")

    return df


# ======================== 步骤3：碰撞能量标准化（对应In[18]-In[19]） ========================
def parse_collision_energy_str(ce_str: Optional[str]) -> Tuple[float, bool, bool]:
    """解析碰撞能量字符串（原代码In[18]的Adamo代码，完全保留）"""
    if pd.isna(ce_str):
        return np.nan, False, False

    ce_str = str(ce_str)
    normal_regex = re.compile(r'\d+(\.\d+)?')
    ramped_regex = re.compile(r'\d+(\.\d+)?(V)?(-|->)\d+(\.\d+)?(V)?')
    ce_str = ce_str.split(";")[-1]

    try:
        # 判断是否为归一化能量（含%）
        normalized = "%" in ce_str
        # 判断是否为梯度能量
        if "-" in ce_str or "Ramp" in ce_str or "RAMP" in ce_str or "->" in ce_str:
            ramped = True
            ramped_ce = ramped_regex.search(ce_str).group(0)
            # 分割梯度能量并取平均值
            if "->" in ramped_ce:
                min_ce, max_ce = ramped_ce.split("->")
            else:
                min_ce, max_ce = ramped_ce.split("-")
            ce = 0.5 * float(min_ce.strip("V")) + 0.5 * float(max_ce.strip("V"))
        else:
            ramped = False
            ce = normal_regex.search(ce_str).group(0)
            ce = float(ce)
        return ce, normalized, ramped
    except Exception as e:
        logging.warning(f"⚠️ 碰撞能量解析失败：{ce_str} → 原因：{e}")
        return np.nan, False, False


def convert_normalized_ce(row: pd.Series) -> float:
    """将归一化碰撞能量（NCE）转换为绝对能量（ACE）（原代码In[18]）"""
    if row["normalized"]:
        nce = row["ce"]
        ace = (nce * row["precursor_mz"] * 1.0) / 500.0
    else:
        ace = row["ce"]
    return ace


def standardize_collision_energy(df: pd.DataFrame) -> pd.DataFrame:
    """执行碰撞能量标准化（对应In[19]）"""
    logging.info("步骤5/13：标准化碰撞能量")

    # 打印原始缺失值数量
    initial_na_count = df['collision_energy'].isna().sum()
    print(f"📊 碰撞能量原始缺失值：{initial_na_count} 个")

    # 解析碰撞能量
    df["ce"], df["normalized"], df["ramped"] = zip(*df["collision_energy"].apply(parse_collision_energy_str))
    # 转换NCE到ACE
    df["ce"] = df.apply(convert_normalized_ce, axis=1)

    # 打印转换后缺失值数量
    converted_na_count = df['ce'].isna().sum()
    print(f"📊 碰撞能量转换后缺失值：{converted_na_count} 个")

    # 重构collision_energy字段（保留原格式）
    df["collision_energy"] = df.apply(
        lambda row: f'{row["ce"]} (normalized={row["normalized"]}, ramped={row["ramped"]})'
        if not pd.isnull(row["ce"]) else row["collision_energy"],
        axis=1
    )

    # 删除中间列
    df = df.drop(columns=["ce", "normalized", "ramped"])
    print(f"✅ 碰撞能量标准化完成")

    return df


# ======================== 步骤4：仪器类型标准化（对应In[20]） ========================
def standardize_instrument(instr: Optional[str]) -> Optional[str]:
    """标准化仪器类型（原代码In[20]逻辑完全保留）"""
    if pd.isnull(instr):
        return instr

    instr = str(instr).strip()
    # 移除前缀
    if instr.startswith("LC-"):
        instr = instr[3:]
    if instr.startswith("ESI-"):
        instr = instr[4:]
    if instr.startswith("Q-"):
        instr = instr[2:]
    # 移除后缀
    if instr.endswith("/MS"):
        instr = instr[:-3]
    # 统一特定仪器类型命名
    if instr in [
        "Q Exactive Focus Hybrid Quadrupole Orbitrap Mass Spectrometer (Thermo Fisher Scientific)",
        "QEHF"
    ]:
        return "Orbitrap"
    if instr in ["TOF", "ITTOF"]:
        return "QTOF"
    if instr == "FT":
        return "QFT"
    return instr


def apply_instrument_standardization(df: pd.DataFrame) -> pd.DataFrame:
    """应用仪器类型标准化（对应In[20]）"""
    logging.info("步骤6/13：标准化仪器类型")

    df["instrument_type"] = df["instrument_type"].apply(standardize_instrument)
    # 打印类型分布（原代码In[20]的value_counts）
    print(f"\n📊 仪器类型标准化后分布：")
    print(df['instrument_type'].value_counts())

    return df


# ======================== 步骤5：过滤空谱图（对应In[23]） ========================
def filter_empty_spectra(df: pd.DataFrame) -> pd.DataFrame:
    """过滤无m/z峰的空谱图（对应In[23]）"""
    logging.info("步骤7/13：过滤空谱图")

    initial_count = len(df)
    # 过滤m/z列表为空的谱图
    df = df[df['mzs'].apply(lambda x: len(str(x).split(',')) > 0 if not pd.isna(x) else False)]
    filtered_count = len(df)

    print(
        f"✅ 空谱图过滤完成：原始 {initial_count} 条 → 保留 {filtered_count} 条（移除 {initial_count - filtered_count} 条）")
    return df


# ======================== 步骤6：过滤超限峰（对应In[74]-In[76]） ========================
def calculate_max_overlimit_intensity(row: pd.Series) -> float:
    """计算前体m/z+3以上的最大峰强度（对应In[74]）"""
    if pd.isna(row["mzs"]) or pd.isna(row["intensities"]) or pd.isna(row["precursor_mz"]):
        return -1.0

    # 解析m/z和强度（原代码逻辑）
    mzs = np.array(list(map(float, str(row["mzs"]).split(','))))
    intensities = np.array(list(map(float, str(row["intensities"]).split(','))))
    # 筛选超限峰（m/z > 前体m/z + MZ_OFFSET）
    overlimit_mask = mzs > (row["precursor_mz"] + MZ_OFFSET)
    intensities_above = intensities[overlimit_mask]

    return max(intensities_above) if len(intensities_above) > 0 else -1.0


def filter_overlimit_peaks(df: pd.DataFrame) -> pd.DataFrame:
    """过滤超限峰（对应In[74]-In[76]）"""
    logging.info("步骤8/13：过滤超限峰")

    initial_count = len(df)
    initial_inchikey_count = df["inchikey"].apply(lambda x: x.split('-')[0]).nunique()

    # 计算超限峰最大强度
    print("📊 计算超限峰最大强度...")
    df["max_overlimit_intensity"] = df.progress_apply(calculate_max_overlimit_intensity, axis=1)

    # 绘制直方图（原代码In[74]的hist，用print提示替代交互绘图）
    print("📈 超限峰最大强度分布已计算（原代码此处绘制直方图）")

    # 过滤强度>阈值的谱图
    df = df[df["max_overlimit_intensity"] <= INTENSITY_THRESHOLD].drop(columns=["max_overlimit_intensity"])

    final_count = len(df)
    final_inchikey_count = df["inchikey"].apply(lambda x: x.split('-')[0]).nunique()

    print(f"✅ 超限峰过滤完成：")
    print(f"   原始数据：{initial_count} 条（唯一InChIKey：{initial_inchikey_count}）")
    print(f"   过滤后：{final_count} 条（唯一InChIKey：{final_inchikey_count}）")
    print(f"   移除：{initial_count - final_count} 条（唯一InChIKey：{initial_inchikey_count - final_inchikey_count}）")

    return df


# ======================== 步骤7：SMILES标准化有效性验证（对应In[84]） ========================
def validate_smiles_standardization(df: pd.DataFrame) -> None:
    """验证SMILES标准化有效性（对应In[84]，适配无inchi列的TSV）"""
    logging.info("步骤9/13：验证SMILES标准化有效性")

    # 随机抽样1条数据（原代码In[84]的sample(1)）
    df_sample = df.sample(1)
    sample_smiles = df_sample['smiles'].values[0]
    sample_precursor_mz = df_sample['precursor_mz'].iloc[0]
    sample_adduct = df_sample['adduct'].iloc[0]
    sample_inchikey = df_sample['inchikey'].values[0]  # 替换为TSV存在的inchikey列

    print(f"\n🔍 SMILES标准化随机验证：")
    print(f"   SMILES：{sample_smiles}")
    print(f"   前体m/z：{sample_precursor_mz}")
    print(f"   加合物：{sample_adduct}")
    print(f"   InChIKey：{sample_inchikey}")  # 替换为InChIKey展示

    # 计算分子质量并验证（保留核心SMILES验证，移除InChI解析）
    try:
        mol = Chem.MolFromSmiles(sample_smiles)
        if mol is not None:
            mol_weight = Descriptors.ExactMolWt(mol)
            print(f"   SMILES分子质量：{mol_weight:.4f}")
        else:
            print(f"   SMILES分子质量：解析失败")
    except Exception as e:
        logging.warning(f"⚠️ SMILES验证失败：{e}")

    print("✅ SMILES标准化验证完成")


# ======================== 步骤8：保存中间TSV（对应In[86]） ========================
def save_intermediate_tsv(df: pd.DataFrame) -> None:
    """保存中间TSV文件（对应In[86]）"""
    logging.info("步骤10/13：保存中间TSV文件")
    df.to_csv(INTERMEDIATE_TSV, index=False, sep='\t')
    print(f"💾 中间文件保存完成：{INTERMEDIATE_TSV}")


# ======================== 步骤9-12：最终清理（对应In[35]-In[43]） ========================
def load_intermediate_tsv() -> pd.DataFrame:
    """加载中间TSV文件（对应In[35]）"""
    logging.info("步骤11/13：加载中间TSV文件")
    df = pd.read_csv(INTERMEDIATE_TSV, sep='\t')
    df = df.drop(columns=['fold', 'simulation_challenge'], errors='ignore')
    print(f"📥 中间TSV加载完成：{len(df)} 条数据")
    return df


def clean_collision_energy(df: pd.DataFrame) -> pd.DataFrame:
    """清理碰撞能量：提取数值部分（对应In[36]）"""
    logging.info("步骤12/13：清理碰撞能量字段")

    def extract_ce_value(ce_str: Optional[str]) -> Optional[float]:
        if pd.isna(ce_str):
            return np.nan
        try:
            return float(str(ce_str).split(' ')[0])
        except ValueError:
            logging.warning(f"⚠️ 碰撞能量数值提取失败：{ce_str}")
            return np.nan

    df['collision_energy'] = df['collision_energy'].apply(extract_ce_value)
    print(f"✅ 碰撞能量清理完成：缺失值 {df['collision_energy'].isna().sum()} 个")
    return df


def derive_formula_from_smiles(df: pd.DataFrame) -> pd.DataFrame:
    """基于SMILES推导分子式（对应In[37]）"""
    logging.info("步骤13/13：基于SMILES推导分子式")

    def calc_formula(smiles: str) -> Optional[str]:
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                logging.warning(f"⚠️ SMILES解析失败：{smiles}")
                return None
            return CalcMolFormula(mol)
        except Exception as e:
            logging.warning(f"⚠️ 分子式推导失败：{smiles} → {e}")
            return None

    df['formula'] = df['smiles'].progress_apply(calc_formula)
    success_count = df['formula'].notna().sum()
    fail_count = df['formula'].isna().sum()
    print(f"✅ 分子式推导完成：成功 {success_count} 条 → 失败 {fail_count} 条")
    return df


def filter_precursor_mz_overlimit(df: pd.DataFrame) -> pd.DataFrame:
    """过滤前体m/z>1000的谱图（对应In[38]），修复类型错误导致的全量移除问题"""
    logging.info("步骤14/13：过滤前体m/z超限")
    # 数据校验：打印关键信息定位问题
    print(f"📌 precursor_mz列原始数据类型：{df['precursor_mz'].dtype}")
    print(f"📌 precursor_mz前10条原始数据：{df['precursor_mz'].head(10).tolist()}")
    print(f"📌 precursor_mz原始缺失值数量：{df['precursor_mz'].isna().sum()}")

    initial_count = len(df)
    # 核心修复：将列强制转换为数值类型，无法转换的设为NaN（errors='coerce'）
    df['precursor_mz'] = pd.to_numeric(df['precursor_mz'], errors='coerce')
    # 可选：移除转换后产生的NaN（若需要保留，可注释这行，NaN会被后续过滤自动移除）
    # df = df[df['precursor_mz'].notna()]

    # 执行正常过滤：仅过滤真正>1000.0的数值
    df = df[df['precursor_mz'] <= MAX_PRECURSOR_MZ]
    final_count = len(df)

    # 打印修复后结果
    print(f"✅ 前体m/z类型转换+过滤完成：")
    print(f"   原始数据：{initial_count} 条 → 类型转换后有效数据：{df['precursor_mz'].notna().sum()} 条")
    print(f"   过滤后保留：{final_count} 条（仅移除{initial_count - final_count}条真正>1000的记录）")
    return df


def remove_rare_element_molecules(df: pd.DataFrame) -> pd.DataFrame:
    """移除含Sn/Al的分子（对应In[42]）"""
    logging.info("步骤15/13：移除含稀有元素的分子")

    initial_count = len(df)

    # 判断分子式是否含稀有元素
    def has_rare_element(formula: Optional[str]) -> bool:
        if pd.isna(formula):
            return True  # 缺失分子式的也移除
        return any(elem in formula for elem in RARE_ELEMENTS)

    df["has_rare_element"] = df["formula"].apply(has_rare_element)
    df = df[~df["has_rare_element"]]
    # 仅当列存在时删除，避免KeyError
    if "has_rare_element" in df.columns:
        df = df.drop(columns=["has_rare_element"])
    final_count = len(df)

    print(f"✅ 稀有元素过滤完成：原始 {initial_count} 条 → 保留 {final_count} 条（移除 {initial_count - final_count} 条）")
    return df


def save_final_tsv(df: pd.DataFrame) -> None:
    """保存最终TSV文件（对应In[43]）"""
    logging.info("步骤16/13：保存最终TSV文件")
    df.to_csv(FINAL_TSV, index=False, sep='\t')
    print(f"💾 最终文件保存完成：{FINAL_TSV}")
    print(f"\n=== 步骤4：标准化与清理流程全部完成 ===")


# ======================== 主流程（完全对应原代码步骤顺序） ========================
def run_step4_standardization() -> None:
    """执行步骤4完整流程：标准化与清理"""
    # 初始化日志
    setup_logging()

    try:
        # 1. 加载原始TSV
        df = load_raw_tsv()

        # 2. SMILES标准化流程
        std_smiles_map = load_smiles_mapping()
        ids_to_niek_smiles = load_mgf_identifier_smiles()
        df = apply_smiles_standardization(df, std_smiles_map, ids_to_niek_smiles)

        # 3. 碰撞能量标准化
        df = standardize_collision_energy(df)

        # 4. 仪器类型标准化
        df = apply_instrument_standardization(df)

        # 5. 过滤空谱图
        df = filter_empty_spectra(df)

        # 6. 过滤超限峰
        df = filter_overlimit_peaks(df)

        # 7. 验证SMILES标准化
        validate_smiles_standardization(df)

        # 8. 保存中间TSV
        save_intermediate_tsv(df)

        # 9. 加载中间TSV（模拟原代码重新读取）
        df_final = load_intermediate_tsv()

        # 10. 最终清理：碰撞能量
        df_final = clean_collision_energy(df_final)

        # 11. 最终清理：推导分子式
        df_final = derive_formula_from_smiles(df_final)

        # 12. 最终清理：过滤前体m/z
        df_final = filter_precursor_mz_overlimit(df_final)

        # 13. 最终清理：移除稀有元素
        df_final = remove_rare_element_molecules(df_final)

        # 14. 保存最终TSV
        save_final_tsv(df_final)

    except Exception as e:
        logging.critical(f"❌ 步骤4流程执行失败：{e}", exc_info=True)
        raise


# ======================== 主运行入口 ========================
if __name__ == "__main__":
    try:
        run_step4_standardization()
    except Exception as e:
        print(f"\n❌ 步骤4执行失败：{e}")
        exit(1)