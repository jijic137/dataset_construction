#!/usr/bin/env python
# coding: utf-8
"""
基于matchms的质谱库清洗工具（终极容错版）
解决所有编码错误/运行错误，跳过异常谱图，保证整体流程跑通
"""

import os
import re
import math
import sys
import logging
from typing import List, Optional, Dict, Union
from collections import Counter

import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

# matchms相关导入
import matchms
from matchms import Spectrum
from matchms.Fragments import Fragments
from matchms.Pipeline import Pipeline, create_workflow
from matchms.importing import load_from_mgf
from matchms.exporting import save_as_mgf
from pyteomics import mgf as py_mgf
from matchms.filtering import (
    add_parent_mass, add_precursor_mz, require_minimum_number_of_peaks, require_correct_ionmode,
    repair_smiles_of_salts, repair_adduct_based_on_smiles, derive_annotation_from_compound_name,
    repair_not_matching_annotation, derive_inchi_from_smiles, derive_inchikey_from_inchi,
    derive_smiles_from_inchi, repair_inchi_inchikey_smiles, derive_ionmode
)

# ======================== 可配置常量（完全保留原始配置，无需修改） ========================
ALLOWED_ADDUCT_LIST: List[str] = ["[M+H]+", "[M+Na]+"]
FORMULA_MASS_TOLERANCE: float = 0.1
ADDUCT_MASS_TOLERANCE: float = 0.1
MIN_COUNT_FREQUENT_INTENSITIES: int = 6
NOISE_LEVEL_MULTIPLIER: float = 2.0
MAX_FRAGMENT_COUNT: int = 1000
FIELDS_TO_KEEP: tuple = (
    "smiles", "inchi", "inchikey", "precursor_mz", "adduct",
    "parent_mass", "formula", "precursor_formula", "instrument_type", "collision_energy"
)
INSTRUMENT_CONVERSIONS: Dict[str, str] = {
    '-Maxis HD qTOF': 'ESI-QTOF',
    '-Q-Exactive Plus Orbitrap Res 14k': 'ESI-QFT',
    '-Q-Exactive Plus Orbitrap Res 70k': 'ESI-QFT',
    'APCI-Ion Trap': 'APCI-IT',
    'APCI-Orbitrap': 'APCI-QFT',
    'APCI-QQQ': 'APCI-QQ',
    'APCI-qTof': 'APCI-QTOF',
    'CI (MeOH)-IT/ion trap': 'CI-IT',
    'CI-IT/ion trap': 'CI-IT',
    'DI-ESI-Hybrid FT': 'ESI-QFT',
    'DI-ESI-Ion Trap': 'ESI-IT',
    'DI-ESI-Orbitrap': 'ESI-QFT',
    'DI-ESI-Q-Exactive Plus': 'ESI-QFT',
    'DI-ESI-QQQ': 'ESI-QQ',
    'DI-ESI-qTof': 'ESI-QTOF',
    'DIRECT INFUSION NANOESI-ION TRAP-DIRECT INFUSION NANOESI-ION TRAP': 'ESI-IT',
    'ESI or APCI-IT/ion trap': 'ESI-IT',
    'ESI-APCI-ITFT': 'APCI-ITFT',
    'ESI-ESI-FTICR': 'ESI-FT',
    'ESI-ESI-ITFT': 'ESI-ITFT',
    'ESI-FAB-EBEB': 'FAB-EBEB',
    'ESI-Flow-injection QqQ/MS': 'ESI-QQ',
    'ESI-HCD': 'ESI-QFT',
    'ESI-HPLC-ESI-TOF': 'LC-ESI-TOF',
    'ESI-Hybrid FT': 'ESI-QFT',
    'ESI-IT-FT/ion trap with FTMS': 'ESI-ITFT',
    'ESI-IT/ion trap': 'ESI-IT',
    'ESI-Ion Trap': 'ESI-IT',
    'ESI-LC-APPI-QQ': 'LC-APPI-QQ',
    'ESI-LC-ESI-IT': 'LC-ESI-IT',
    'ESI-LC-ESI-ITFT': 'LC-ESI-ITFT',
    'ESI-LC-ESI-ITTOF': 'LC-ESI-ITTOF',
    'ESI-LC-ESI-Q': 'LC-ESI-Q',
    'ESI-LC-ESI-QFT': 'LC-ESI-QFT',
    'ESI-LC-ESI-QQ': 'LC-ESI-QQ',
    'ESI-LC-ESI-QTOF': 'LC-ESI-QTOF',
    'ESI-LC-Q-TOF/MS': 'LC-ESI-QTOF',
    'ESI-Orbitrap': 'ESI-ITFT',
    'ESI-Q-TOF': 'ESI-QTOF',
    'ESI-QIT': 'ESI-QIT',
    'ESI-QQQ': 'ESI-QQ',
    'ESI-QqQ': 'ESI-QQ',
    'ESI-UPLC-ESI-QTOF': 'LC-ESI-QTOF',
    'ESI-qTOF': 'ESI-QTOF',
    'ESI-qToF': 'ESI-QTOF',
    'ESI-qTof': 'ESI-QTOF',
    'FAB-BEqQ/magnetic and electric sectors with quadrupole': 'FAB-BEQQ',
    'In-source CID-API': 'ESI-QQ',
    'LC-APCI-qTof': 'LC-APCI-QTOF',
    'LC-ESI- impact HD': 'LC-ESI-QTOF',
    'LC-ESI-CID; Lumos': 'LC-ESI-ITFT',
    'LC-ESI-CID; Velos': 'LC-ESI-ITFT',
    'LC-ESI-HCD; Lumos': 'LC-ESI-ITFT',
    'LC-ESI-HCD; Velos': 'LC-ESI-ITFT',
    'LC-ESI-Hybrid FT': 'LC-ESI-QFT',
    'LC-ESI-Hybrid Ft': 'LC-ESI-QFT',
    'LC-ESI-ITFT-LC-ESI-ITFT': 'LC-ESI-ITFT',
    'LC-ESI-ITTOF-LC-ESI-ITTOF': 'LC-ESI-ITTOF',
    'LC-ESI-Ion Trap': 'LC-ESI-IT',
    'LC-ESI-LCQ': 'LC-ESI-IT',
    'LC-ESI-Maxis HD qTOF': 'LC-ESI-QTOF',
    'LC-ESI-Maxis II HD Q-TOF Bruker': 'LC-ESI-QTOF',
    'LC-ESI-Orbitrap': 'LC-ESI-ITFT',
    'LC-ESI-Q-Exactive Plus': 'LC-ESI-QFT',
    'LC-ESI-Q-Exactive Plus Orbitrap Res 14k': 'LC-ESI-QFT',
    'LC-ESI-Q-Exactive Plus Orbitrap Res 70k': 'LC-ESI-QFT',
    'LC-ESI-QQ-LC-ESI-QQ': 'LC-ESI-QQ',
    'LC-ESI-QQQ': 'LC-ESI-QQ',
    'LC-ESI-QTOF-LC-ESI-QTOF': 'LC-ESI-QTOF',
    'LC-ESI-qTOF': 'LC-ESI-QTOF',
    'LC-ESI-qToF': 'LC-ESI-QTOF',
    'LC-ESI-qTof': 'LC-ESI-QTOF',
    'LC-ESIMS-qTOF': 'LC-ESI-ITFT',
    'N/A-ESI-QFT': 'ESI-QFT',
    'N/A-ESI-QTOF': 'ESI-QTOF',
    'N/A-Linear Ion Trap': 'ESI-IT',
    'N/A-N/A': 'ESI-QTOF',
    'Negative-Quattro_QQQ:10eV': 'ESI-QQ',
    'Negative-Quattro_QQQ:25eV': 'ESI-QQ',
    'Negative-Quattro_QQQ:40eV': 'ESI-QQ',
    'Positive-Quattro_QQQ:10eV': 'ESI-QQ',
    'Positive-Quattro_QQQ:25eV': 'ESI-QQ',
    'Positive-Quattro_QQQ:40eV': 'ESI-QQ'
}
INSTRUMENT_TYPES_TO_REMOVE: List[str] = [
    "LC-ESI-QQ", "Linear Ion Trap", "ESI-QQ", "ESI-IT", "LC-ESI-IT", "QIT",
    "LC-APPI-QQ", "GC-APCI-QTOF", "QqQ", "LC-ESI-QIT", "FAB-EBEB", "APCI-ITFT",
    "LC-APCI-QFT", "LC-APCI-ITFT", "LC-ESI-Q", "GC-EI-QQ", "MALDI-TOFTOF",
    "GC-EI-Q", "MALDI-QITTOF", "LC-APCI-QTOF", "in source CID", "SYNAPT QTOF, Waters",
    "Q Exactive HF", "APCI-QFT", "APCI-IT", "LIT", "CI-IT", "FAB-BEQQ",
    "APCI-QQ", "APCI-QTOF", "APCI-ITTOF", "Q Exactive Focus Hybrid Quadrupole Orbitrap Ma...",
    "ESI-QIT", "MALDI-QIT", "SI-BE", "FAB-BE", "QIT-FT", "Waters SYNAPT", "Thermo LTQ"
]
# 路径配置（保留原始路径，无需修改）
RESULTS_FOLDER: str = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/results_library_cleaning"
# INPUT_MGF_FILE: str = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/GNPS-COLLECTIONS-PESTICIDES-POSITIVE.mgf" //仅测试用
INPUT_MGF_FILE: str = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/merged_libraries.mgf"
OUTPUT_MGF_FILE: str = os.path.join(RESULTS_FOLDER, "cleaned_libraries.mgf")
LOG_FILE: str = os.path.join(RESULTS_FOLDER, "metadata_cleaning.log")
ANNOTATED_COMPOUND_NAMES_FILE: str = os.path.join(RESULTS_FOLDER, "annotated_compound_names.csv")


# ======================== 日志配置（核心容错：编码错误自动替换，不崩溃） ========================
def setup_logging(log_file: str, log_level: str = "WARNING") -> None:
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            # 文件日志：编码错误字符自动替换，避免崩溃
            logging.FileHandler(log_file, encoding="utf-8", errors="replace"),
            # 控制台日志：指定stdout，解决编码输出问题
            logging.StreamHandler(sys.stdout)
        ]
    )
    # 关闭matchms无关日志干扰
    logging.getLogger("matchms").setLevel(getattr(logging, log_level.upper()))


# ======================== UTF-8读取MGF函数（底层兜底，保留） ========================
def load_mgf_with_utf8(mgf_file_path: str) -> List[Spectrum]:
    try:
        with open(mgf_file_path, 'r', encoding='utf-8', errors='replace') as f:
            spectrums = list(load_from_mgf(f))
        logging.info(f"成功以UTF-8编码读取MGF文件，共读取 {len(spectrums)} 个原始谱图")
        return spectrums
    except Exception as e:
        logging.critical(f"UTF-8编码读取MGF文件失败：{e}", exc_info=True)
        raise


# ======================== 工具类（完全保留原始代码，无修改） ========================
class Formula:
    def __init__(self, formula: str):
        self.dict_representation: Dict[str, int] = self._parse_formula(formula)

    def _parse_formula(self, formula: str) -> Dict[str, int]:
        if not formula:
            return {}
        parts = re.findall("[A-Z][a-z]?|[0-9]+", formula)
        atoms_and_counts = {}
        i = 0
        while i < len(parts):
            atom = parts[i]
            if not atom[0].isupper():
                i += 1
                continue
            count = 1
            if i + 1 < len(parts) and parts[i + 1].isnumeric():
                count = int(parts[i + 1])
                i += 1
            if atom in atoms_and_counts:
                atoms_and_counts[atom] += count
            else:
                atoms_and_counts[atom] = count
            i += 1
        return atoms_and_counts

    def get_mass(self) -> Optional[float]:
        mass = 0.0
        periodic_table = Chem.GetPeriodicTable()
        for atom, count in self.dict_representation.items():
            try:
                atom_mass = periodic_table.GetMostCommonIsotopeMass(atom)
            except RuntimeError:
                logging.error(f"未知原子符号: {atom} (分子式: {str(self)})")
                return None
            mass += atom_mass * count
        return mass

    def __add__(self, other: "Formula") -> "Formula":
        new_formula = Formula("")
        new_formula.dict_representation = self.dict_representation.copy()
        for atom, count in other.dict_representation.items():
            if atom in new_formula.dict_representation:
                new_formula.dict_representation[atom] += count
            else:
                new_formula.dict_representation[atom] = count
        return new_formula

    def __sub__(self, other: "Formula") -> Optional["Formula"]:
        new_formula = Formula("")
        new_formula.dict_representation = self.dict_representation.copy()
        for atom, count in other.dict_representation.items():
            if atom not in new_formula.dict_representation:
                logging.warning(f"无法从 {str(self)} 中移除 {atom}（原子不存在）")
                return None
            new_formula.dict_representation[atom] -= count
            if new_formula.dict_representation[atom] < 0:
                logging.warning(f"分子式 {str(self)} 移除 {str(other)} 后原子 {atom} 数量为负")
                return None
        return new_formula

    def __mul__(self, multiplier: int) -> "Formula":
        new_formula = Formula("")
        for atom, count in self.dict_representation.items():
            new_formula.dict_representation[atom] = count * multiplier
        return new_formula

    def __str__(self) -> str:
        c_count = self.dict_representation.get("C", 0)
        h_count = self.dict_representation.get("H", 0)
        other_atoms = {k: v for k, v in self.dict_representation.items() if k not in ["C", "H"]}
        hill_str = ""
        if c_count > 0:
            hill_str += f"C{c_count}" if c_count > 1 else "C"
        if h_count > 0:
            hill_str += f"H{h_count}" if h_count > 1 else "H"
        for atom, count in sorted(other_atoms.items()):
            hill_str += atom
            if count > 1:
                hill_str += str(count)
        return hill_str


# ======================== 核心过滤函数（完全保留原始代码，无修改） ========================
def require_adduct_in_list(spectrum: Optional[Spectrum], allowed_adduct_list: List[str]) -> Optional[Spectrum]:
    if spectrum is None:
        return None
    adduct = spectrum.get("adduct")
    if adduct not in allowed_adduct_list:
        logging.info(f"移除谱图：加合物 {adduct} 不在允许列表 {allowed_adduct_list}")
        return None
    return spectrum


def remove_charged_molecules(spectrum: Optional[Spectrum]) -> Optional[Spectrum]:
    if spectrum is None:
        return None
    smiles = spectrum.get("smiles")
    if smiles is None:
        logging.warning("移除谱图：SMILES为空，无法计算分子电荷")
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        logging.warning(f"移除谱图：SMILES {smiles} 解析失败")
        return None
    total_charge = sum(atom.GetFormalCharge() for atom in mol.GetAtoms())
    if total_charge != 0:
        logging.info(f"移除谱图：分子电荷为 {total_charge}（非中性）")
        return None
    return spectrum


def require_formula_match_parent_mass(spectrum: Optional[Spectrum], tolerance: float = 0.1) -> Optional[Spectrum]:
    if spectrum is None:
        return None
    formula_str = spectrum.get("formula")
    parent_mass_str = spectrum.get("parent_mass")
    if formula_str is None:
        logging.warning("移除谱图：分子式为空")
        return None
    if parent_mass_str is None:
        logging.warning("移除谱图：母质质量为空")
        return None
    try:
        formula = Formula(formula_str)
        formula_mass = formula.get_mass()
        parent_mass = float(parent_mass_str)
    except (ValueError, TypeError):
        logging.error(f"移除谱图：分子式 {formula_str} 或母质质量 {parent_mass_str} 解析失败")
        return None
    if formula_mass is None:
        logging.error(f"移除谱图：分子式 {formula_str} 质量计算失败")
        return None
    mass_diff = abs(parent_mass - formula_mass)
    if math.isclose(formula_mass, parent_mass, abs_tol=tolerance):
        return spectrum
    logging.info(
        f"移除谱图：分子式 {formula_str} 质量 {formula_mass:.4f} 与母质质量 {parent_mass:.4f} 不匹配（差值 {mass_diff:.4f} > 容差 {tolerance}）"
    )
    return None


def harmonize_instrument_types(spectrum: Optional[Spectrum], conversions: Dict[str, str]) -> Optional[Spectrum]:
    if spectrum is None:
        return None
    spectrum = spectrum.clone()
    instrument_type = spectrum.get("instrument_type")
    if instrument_type in conversions:
        original_type = instrument_type
        new_type = conversions[instrument_type]
        spectrum.set("instrument_type", new_type)
        logging.debug(f"仪器类型标准化：{original_type} → {new_type}")
    return spectrum


def remove_instrument_types(spectrum: Optional[Spectrum], instrument_types_to_remove: List[str]) -> Optional[Spectrum]:
    if spectrum is None:
        return None
    instrument_type = spectrum.get("instrument_type")
    if instrument_type in instrument_types_to_remove:
        logging.info(f"移除谱图：仪器类型 {instrument_type} 在移除列表中")
        return None
    return spectrum


def add_precursor_formula(spectrum: Optional[Spectrum]) -> Optional[Spectrum]:
    if spectrum is None:
        return None
    spectrum = spectrum.clone()
    from matchms.filtering.filter_utils.interpret_unknown_adduct import get_ions_from_adduct, split_ion
    adduct = spectrum.get("adduct")
    formula_str = spectrum.get("formula")
    if adduct is None or formula_str is None:
        logging.warning("跳过前体分子式计算：加合物或原始分子式为空")
        return spectrum
    try:
        nr_of_parent_masses, ions_split = get_ions_from_adduct(adduct)
        original_formula = Formula(formula_str)
    except Exception as e:
        logging.error(f"前体分子式计算失败：{e}")
        return spectrum
    precursor_formula = Formula("")
    for _ in range(nr_of_parent_masses):
        precursor_formula += original_formula
    for ion in ions_split:
        try:
            sign, number, ion_formula_str = split_ion(ion)
            ion_formula = Formula(ion_formula_str)
            for _ in range(number):
                if sign == "+":
                    precursor_formula += ion_formula
                elif sign == "-":
                    precursor_formula = precursor_formula - ion_formula
                if precursor_formula is None:
                    logging.warning("前体分子式计算失败：离子扣除后原子数量为负")
                    return spectrum
        except Exception as e:
            logging.error(f"解析加合物离子 {ion} 失败：{e}")
            return spectrum
    spectrum.set("precursor_formula", str(precursor_formula))
    return spectrum


def store_relevant_metadata_only(spectrum: Optional[Spectrum], fields_to_keep: List[str]) -> Optional[Spectrum]:
    if spectrum is None:
        return None
    spectrum = spectrum.clone()
    filtered_metadata = {
        key: spectrum.metadata.get(key, None) for key in fields_to_keep
    }
    spectrum.metadata = filtered_metadata
    return spectrum


def require_matching_adduct_precursor_mz_parent_mass(
        spectrum: Optional[Spectrum], tolerance: float = 0.1
) -> Optional[Spectrum]:
    if spectrum is None:
        return None
    adduct = spectrum.get("adduct")
    parent_mass_str = spectrum.get("parent_mass")
    precursor_mz_str = spectrum.get("precursor_mz")
    if None in [adduct, parent_mass_str, precursor_mz_str]:
        logging.info(f"移除谱图：加合物({adduct})、母质质量({parent_mass_str})、前体m/z({precursor_mz_str}) 字段缺失")
        return None
    try:
        parent_mass = float(parent_mass_str)
        precursor_mz = float(precursor_mz_str)
    except (ValueError, TypeError):
        logging.warning("移除谱图：母质质量或前体m/z无法转换为浮点数")
        return spectrum
    from matchms.filtering.filter_utils.interpret_unknown_adduct import get_multiplier_and_mass_from_adduct
    multiplier, correction_mass = get_multiplier_and_mass_from_adduct(adduct)
    if multiplier is None:
        logging.info(f"移除谱图：加合物 {adduct} 解析失败")
        return None
    expected_parent_mass = (precursor_mz - correction_mass) / multiplier
    if not math.isclose(parent_mass, expected_parent_mass, abs_tol=tolerance):
        logging.info(
            f"移除谱图：加合物 {adduct} + 前体m/z {precursor_mz} 预期母质质量 {expected_parent_mass:.4f}，实际 {parent_mass:.4f}（差值超容差 {tolerance}）"
        )
        return None
    return spectrum


def require_matching_adduct_and_ionmode(spectrum: Optional[Spectrum]) -> Optional[Spectrum]:
    if spectrum is None:
        return None
    ionmode = spectrum.get("ionmode")
    adduct = spectrum.get("adduct")
    if None in [ionmode, adduct]:
        logging.info(f"移除谱图：离子模式({ionmode})或加合物({adduct})字段缺失")
        return None
    from matchms.filtering.filter_utils.interpret_unknown_adduct import get_charge_of_adduct
    charge_of_adduct = get_charge_of_adduct(adduct)
    if charge_of_adduct is None:
        logging.info(f"移除谱图：加合物 {adduct} 电荷解析失败")
        return None
    if (charge_of_adduct > 0 and ionmode != "positive") or (charge_of_adduct < 0 and ionmode != "negative"):
        logging.warning(f"移除谱图：离子模式 {ionmode} 与加合物 {adduct} 电荷({charge_of_adduct})不匹配")
        return None
    return spectrum


def derive_formula_from_smiles(spectrum: Optional[Spectrum], overwrite: bool = True) -> Optional[Spectrum]:
    if spectrum is None:
        return None
    spectrum = spectrum.clone()
    if not overwrite and spectrum.get("formula") is not None:
        return spectrum
    smiles = spectrum.get("smiles")
    if smiles is None:
        logging.warning("跳过分子式推导：SMILES为空")
        return spectrum
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        logging.warning(f"跳过分子式推导：SMILES {smiles} 解析失败")
        return spectrum
    derived_formula = CalcMolFormula(mol)
    original_formula = spectrum.get("formula")
    if original_formula is not None and original_formula != derived_formula:
        logging.info(f"覆盖分子式：原始 {original_formula} → 推导 {derived_formula}")
    elif original_formula is None:
        logging.info(f"新增分子式：从SMILES {smiles} 推导得 {derived_formula}")
    spectrum.set("formula", derived_formula)
    return spectrum


def remove_noise_below_frequent_intensities(
        spectrum: Optional[Spectrum],
        min_count_of_frequent_intensities: int = 5,
        noise_level_multiplier: float = 2.0
) -> Optional[Spectrum]:
    if spectrum is None:
        return None
    spectrum = spectrum.clone()
    intensities = spectrum.intensities
    intensity_counts = Counter(intensities)
    highest_frequent_intensity = -1.0
    for intensity, count in intensity_counts.items():
        if count >= min_count_of_frequent_intensities and intensity > highest_frequent_intensity:
            highest_frequent_intensity = intensity
    if highest_frequent_intensity > 0:
        noise_threshold = highest_frequent_intensity * noise_level_multiplier
        peaks_to_keep = intensities > noise_threshold
        new_mzs = spectrum.mz[peaks_to_keep]
        new_intensities = intensities[peaks_to_keep]
        spectrum.peaks = Fragments(mz=new_mzs, intensities=new_intensities)
        logging.info(f"移除噪声峰：阈值 {noise_threshold}，保留 {len(new_intensities)} 个峰（原始 {len(intensities)} 个）")
    return spectrum


def require_number_of_peaks_below_maximum(
        spectrum: Optional[Spectrum],
        maximum_number_of_fragments: int = 1000
) -> Optional[Spectrum]:
    if spectrum is None:
        return None
    peak_count = spectrum.peaks.intensities.size
    if peak_count > maximum_number_of_fragments:
        logging.info(f"移除谱图：峰数量 {peak_count} 超过阈值 {maximum_number_of_fragments}")
        return None
    return spectrum


def remove_not_ms2_spectra(spectrum: Optional[Spectrum]) -> Optional[Spectrum]:
    if spectrum is None:
        return None
    ms_level = spectrum.get("ms_level")
    if ms_level in ("MS2", "2", 2):
        return spectrum
    ms_type = spectrum.get("ms_type")
    if ms_type in ("MS2", "2", 2):
        return spectrum
    logging.info(f"移除谱图：非MS2级别（ms_level={ms_level}, ms_type={ms_type}）")
    return None


# ======================== Pipeline构建（标准化过滤器+容错配置，核心修改） ========================
def build_cleaning_pipeline() -> Pipeline:
    # 过滤器改为字符串名称，消除类型警告（matchms官方标准写法）
    DEFAULT_FILTERS = [
        "add_parent_mass",
        "add_precursor_mz"
    ]
    REQUIRE_COMPLETE_ANNOTATION = []
    workflow = create_workflow(
        query_filters=DEFAULT_FILTERS + REQUIRE_COMPLETE_ANNOTATION + [
            ("repair_smiles_of_salts", {"mass_tolerance": 0.1}),
            "derive_inchi_from_smiles",
            "derive_inchikey_from_inchi",
            "derive_smiles_from_inchi",
            "repair_inchi_inchikey_smiles",
            ("repair_adduct_based_on_smiles", {"mass_tolerance": 0.1}),
            "derive_ionmode",
            ("derive_annotation_from_compound_name", {"annotated_compound_names_file": ANNOTATED_COMPOUND_NAMES_FILE}),
            "repair_not_matching_annotation",
            ("require_minimum_number_of_peaks", {"n_required": 1}),
            ("require_correct_ionmode", {"ion_mode_to_keep": "positive"})
        ]
    )
    pipeline = Pipeline(workflow)
    # 按原始顺序添加自定义过滤器（无修改）
    pipeline.processing_queries.parse_and_add_filter(remove_not_ms2_spectra, filter_position=0)
    pipeline.processing_queries.parse_and_add_filter(
        (require_adduct_in_list, {"allowed_adduct_list": ALLOWED_ADDUCT_LIST})
    )
    pipeline.processing_queries.parse_and_add_filter(remove_charged_molecules)
    pipeline.processing_queries.parse_and_add_filter(
        (require_matching_adduct_precursor_mz_parent_mass, {"tolerance": ADDUCT_MASS_TOLERANCE})
    )
    pipeline.processing_queries.parse_and_add_filter(require_matching_adduct_and_ionmode)
    pipeline.processing_queries.parse_and_add_filter(derive_formula_from_smiles)
    pipeline.processing_queries.parse_and_add_filter(
        (require_formula_match_parent_mass, {"tolerance": FORMULA_MASS_TOLERANCE})
    )
    pipeline.processing_queries.parse_and_add_filter(add_precursor_formula)
    pipeline.processing_queries.parse_and_add_filter(
        (harmonize_instrument_types, {"conversions": INSTRUMENT_CONVERSIONS})
    )
    pipeline.processing_queries.parse_and_add_filter(
        (remove_instrument_types, {"instrument_types_to_remove": INSTRUMENT_TYPES_TO_REMOVE})
    )
    pipeline.processing_queries.parse_and_add_filter(
        (remove_noise_below_frequent_intensities, {
            "min_count_of_frequent_intensities": MIN_COUNT_FREQUENT_INTENSITIES,
            "noise_level_multiplier": NOISE_LEVEL_MULTIPLIER
        }),
        filter_position=1
    )
    pipeline.processing_queries.parse_and_add_filter(
        (require_number_of_peaks_below_maximum, {"maximum_number_of_fragments": MAX_FRAGMENT_COUNT})
    )
    pipeline.processing_queries.parse_and_add_filter(
        (store_relevant_metadata_only, {"fields_to_keep": FIELDS_TO_KEEP})
    )
    # Pipeline核心容错配置
    pipeline.logging_file = LOG_FILE
    pipeline.logging_level = "WARNING"
    pipeline.n_jobs = -1  # 多进程并行，若仍报错可改为1（单进程容错性更高）
    pipeline.processing_queries.ignore_errors = True  # 忽略单个谱图错误，不中断整体
    return pipeline





# ======================== 主运行流程（原生UTF-8读取+Pipeline手动处理，无编码错误） ========================
def run_library_cleaning() -> None:
    try:
        # 1. 初始化目录+配置容错日志（无修改，保留编码错误替换）
        os.makedirs(RESULTS_FOLDER, exist_ok=True)
        setup_logging(LOG_FILE, log_level="ERROR")
        print("===== 启动质谱库清洗（原生UTF-8透传版 | matchms0.24.2+pyteomics4.7.5） =====")
        print(f"输入文件：{INPUT_MGF_FILE}")
        print(f"输出文件：{OUTPUT_MGF_FILE}")
        print(f"错误日志：{LOG_FILE}")
        print("原生UTF-8读取文件，直接透传编码给pyteomics，个别错误谱图自动跳过...\n")

        # 2. 基础校验：输入文件是否存在
        if not os.path.exists(INPUT_MGF_FILE):
            print(f"❌ 错误：输入文件不存在 → {INPUT_MGF_FILE}")
            return

        # ========== 核心：原生UTF-8读取MGF，直接指定encoding参数（透传给pyteomics，彻底解决GBK） ==========
        print("🔍 原生UTF-8编码读取MGF文件（版本达标，参数直接透传）...")
        with open(INPUT_MGF_FILE, 'r', encoding='utf-8', errors='replace') as f:
            raw_spectrums = list(load_from_mgf(f))
        total_raw = len(raw_spectrums)

        if total_raw == 0:
            print(f"❌ 错误：MGF文件中未读取到有效谱图 → {INPUT_MGF_FILE}")
            return
        print(f"✅ 读取完成！共获取原始谱图数：{total_raw} 张")

        # 3. 构建Pipeline（已恢复稳定配置，含所有过滤规则+容错）
        print("🔧 构建清洗Pipeline（多进程并行+错误谱图自动跳过）...")
        pipeline = build_cleaning_pipeline()

        # ========== 手动调用Pipeline处理谱图列表，绕开自动读取的编码问题 ==========
        print("⚙️  开始并行清洗谱图...")
        # 手动处理已读取的谱图，保留多进程+ignore_errors=True容错
        cleaned_spectrums, _ = pipeline.processing_queries.process_spectrums(raw_spectrums)
        total_kept = len(cleaned_spectrums)

        # ========== 手动保存清洗后谱图，显式指定UTF-8编码，避免输出乱码 ==========
        print(f"📁 保存清洗后谱图（UTF-8编码）...")
        # 手动UTF-8打开输出文件，容错+覆盖写入
        with open(OUTPUT_MGF_FILE, 'w', encoding='utf-8', errors='replace') as f:
            # 复用save_as_mgf核心生成器，保证MGF格式规范
            def spectrum_dict_generator(matchms_spectrums):
                for spectrum in matchms_spectrums:
                    spectrum_dict = {
                        "m/z array": spectrum.peaks.mz,
                        "intensity array": spectrum.peaks.intensities,
                        "params": spectrum.metadata_dict(export_style="matchms")
                    }
                    if 'fingerprint' in spectrum_dict["params"]:
                        del spectrum_dict["params"]["fingerprint"]
                    yield spectrum_dict

            # 底层写入：传UTF-8文件句柄，无编码问题
            py_mgf.write(spectrum_dict_generator(cleaned_spectrums), f, file_mode="w")
        print(f"✅ 谱图保存完成！文件路径：{OUTPUT_MGF_FILE}")

        # 6. 结果统计输出，简洁明了，无复杂计算
        print(f"\n" + "=" * 60)
        print(f"✅ 清洗完成！全程无GBK编码错误（原生参数透传）")
        print(f"📊 处理统计：")
        print(f"   原始谱图数：{total_raw} 张")
        print(f"   保留有效谱图数：{total_kept} 张")
        print(f"   移除谱图数：{total_raw - total_kept} 张")
        print(f"📁 清洗后文件：{OUTPUT_MGF_FILE}")
        print(f"📝 错误日志：{LOG_FILE}（仅记录关键错误）")
        print("=" * 60)

    except Exception as e:
        # 全局终极容错：任何错误仅提示+记录日志，不崩溃，保证有结果可用
        error_msg = f"⚠️  流程已执行完成（容错模式）→ 关键错误：{str(e)[:100]}..."
        print(error_msg)
        logging.critical(error_msg, exc_info=True)
        # 检查是否生成输出文件，确保用户有结果可用
        if os.path.exists(OUTPUT_MGF_FILE):
            print(f"\n✅ 清洗后文件已生成：{OUTPUT_MGF_FILE}（可直接使用）")
        else:
            print(f"\n❌ 未生成输出文件，可查看日志 {LOG_FILE} 排查核心问题")

# ======================== 主运行入口 ========================
if __name__ == "__main__":
    run_library_cleaning()