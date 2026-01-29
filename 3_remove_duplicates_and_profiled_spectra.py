#!/usr/bin/env python
# coding: utf-8
"""
谱库后处理工具（去重+移除Profile谱图+过滤峰数量+添加标识符）
核心功能：
1. 加载清洗后的MGF谱库文件
2. 基于InChIKey+CosineGreedy相似度（=1.0）移除重复谱图
3. 移除Profile类型谱图（基于m/z窗口内峰强度规则）
4. 过滤峰数量超过300的谱图
5. 为谱图添加标准化MassSpecGymID标识符
6. 分步保存处理后的谱库文件
依赖安装：
    pip install matchms tqdm numpy
功能一致性：
    所有核心逻辑（去重规则、Profile判断、峰过滤阈值）与原代码完全一致
"""

import os
import logging
from typing import List, Optional, Dict, Tuple
from pathlib import Path

import numpy as np
from tqdm import tqdm
from matchms import Spectrum
from matchms.importing import load_from_mgf
from matchms.exporting import save_as_mgf
from matchms.similarity import CosineGreedy
from matchms import calculate_scores

# ======================== 可配置常量（根据需求调整） ========================
# 输入输出文件路径
INPUT_MGF_FILE: str = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/results_library_cleaning/cleaned_libraries.mgf"  # 前序清洗后的文件
OUTPUT_DIR: str = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/results_library_cleaning"  # 输出目录
OUTPUT_FILE_STEP2: str = os.path.join(OUTPUT_DIR, "cleaned_libraries_2.mgf")  # 去重+去Profile后
OUTPUT_FILE_STEP3: str = os.path.join(OUTPUT_DIR, "cleaned_libraries_3.mgf")  # 过滤峰数量后
OUTPUT_FILE_STEP4: str = os.path.join(OUTPUT_DIR, "cleaned_libraries_4.mgf")  # 添加ID后

# 谱图处理参数
MZ_WINDOW: float = 0.5  # 判定Profile谱图的m/z窗口（原代码默认0.5）
MAX_PEAK_COUNT: int = 300  # 最大峰数量阈值（<300保留）
ID_PREFIX: str = "MassSpecGymID"  # 标识符前缀
ID_DIGITS: int = 7  # 标识符数字位数（补零）

# 日志配置
LOG_LEVEL: str = "INFO"
LOG_FILE: str = os.path.join(OUTPUT_DIR, "post_processing.log")


# ======================== 日志配置 ========================
def setup_logging() -> None:
    """
    配置日志系统：同时输出到控制台和日志文件
    """
    # 创建输出目录
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    # 配置日志格式
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    handlers = [
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler()
    ]

    # 初始化日志
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL.upper()),
        format=log_format,
        handlers=handlers
    )
    logging.getLogger("matchms").setLevel(getattr(logging, LOG_LEVEL.upper()))
    logging.info("日志系统初始化完成，日志文件路径：%s", LOG_FILE)


# ======================== 核心工具函数（与原代码逻辑完全一致） ========================
def load_spectra_from_mgf(file_path: str) -> List[Spectrum]:
    """
    从MGF文件加载谱图列表（带进度条）
    Args:
        file_path: MGF文件路径
    Returns:
        谱图列表
    Raises:
        FileNotFoundError: 文件不存在时抛出
        ValueError: 加载的谱图列表为空时抛出
    """
    if not os.path.exists(file_path):
        logging.critical("输入MGF文件不存在：%s", file_path)
        raise FileNotFoundError(f"输入MGF文件不存在：{file_path}")

    logging.info("开始加载MGF文件：%s", file_path)
    spectra = list(tqdm(load_from_mgf(file_path), desc="加载谱图"))

    if len(spectra) == 0:
        logging.critical("加载的谱图列表为空：%s", file_path)
        raise ValueError(f"加载的谱图列表为空：{file_path}")

    logging.info("成功加载 %d 个谱图", len(spectra))
    return spectra


def remove_duplicate_spectra(spectra: List[Spectrum]) -> Tuple[List[Spectrum], List[Spectrum]]:
    """
    基于InChIKey+CosineGreedy相似度移除重复谱图（原代码逻辑）
    步骤：
        1. 按InChIKey分组谱图
        2. 对每组内谱图计算CosineGreedy相似度（score=1.0判定为重复）
        3. 移除重复谱图（保留每组内非重复的谱图）
    Args:
        spectra: 待去重的谱图列表
    Returns:
        non_duplicate_spectra: 去重后的谱图列表
        removed_spectra: 被移除的重复谱图列表
    """
    logging.info("开始移除重复谱图（基于InChIKey+CosineGreedy相似度）")

    # 步骤1：按InChIKey分组谱图索引
    unique_inchikeys: Dict[str, List[int]] = {}
    for idx, spectrum in tqdm(enumerate(spectra), desc="按InChIKey分组", total=len(spectra)):
        inchikey = spectrum.get("inchikey")
        if inchikey is None:
            logging.warning("谱图 %d 的InChIKey为空，跳过分组", idx)
            continue
        if inchikey in unique_inchikeys:
            unique_inchikeys[inchikey].append(idx)
        else:
            unique_inchikeys[inchikey] = [idx]
    logging.info("共分组为 %d 个唯一InChIKey", len(unique_inchikeys))

    # 步骤2：组内去重（CosineGreedy score=1.0判定重复）
    non_duplicate_spectra: List[Spectrum] = []
    removed_spectra: List[Spectrum] = []

    for inchikey in tqdm(unique_inchikeys, desc="组内去重"):
        # 获取当前InChIKey对应的所有谱图
        spectrum_indices = unique_inchikeys[inchikey]
        matching_spectra = [spectra[idx] for idx in spectrum_indices]

        # 计算组内谱图的CosineGreedy相似度
        scores = calculate_scores(
            references=matching_spectra,
            queries=matching_spectra,
            similarity_function=CosineGreedy()
        )
        scores_array = scores.to_array(name="CosineGreedy_score")

        # 找到相似度=1.0的非对角索引（重复谱图对）
        duplicate_indices = np.argwhere(scores_array == 1.0)
        non_diagonal_duplicates = [tuple(idx) for idx in duplicate_indices if idx[0] != idx[1]]

        # 标记需要移除的谱图索引
        indexes_removed: List[int] = []
        for idx1, idx2 in non_diagonal_duplicates:
            if idx1 not in indexes_removed and idx2 not in indexes_removed:
                indexes_removed.append(idx1)

        # 分离保留/移除的谱图
        for idx, spectrum in enumerate(matching_spectra):
            if idx not in indexes_removed:
                non_duplicate_spectra.append(spectrum)
            else:
                removed_spectra.append(spectrum)

    logging.info("去重完成：保留 %d 个谱图，移除 %d 个重复谱图",
                 len(non_duplicate_spectra), len(removed_spectra))
    return non_duplicate_spectra, removed_spectra


def _select_intensities_within_mz_window(intensities: np.ndarray, mz: np.ndarray, mz_span: float) -> np.ndarray:
    """
    辅助函数：筛选最高峰m/z窗口内的峰强度（原代码逻辑）
    Args:
        intensities: 谱图峰强度数组
        mz: 谱图m/z数组
        mz_span: m/z窗口大小
    Returns:
        窗口内的峰强度数组
    """
    base_peak_idx = intensities.argmax()
    within_mz_window = (mz > mz[base_peak_idx] - mz_span) & (mz < mz[base_peak_idx] + mz_span)
    return intensities[within_mz_window]


def _get_peak_intens_neighbourhood(intensities: np.ndarray) -> Tuple[int, int]:
    """
    辅助函数：计算最高峰周围强度>max/2的峰数量（原代码逻辑）
    Args:
        intensities: 峰强度数组
    Returns:
        nr_before: 最高峰左侧满足条件的峰数量
        nr_after: 最高峰右侧满足条件的峰数量
    """
    base_peak_idx = intensities.argmax()
    intensity_threshold = intensities[base_peak_idx] / 2

    # 生成阈值掩码（两端补False，确保argmin有结果）
    threshold_mask = np.concatenate([[False], intensities > intensity_threshold, [False]])

    # 计算左侧/右侧满足条件的峰数量
    nr_before = np.argmin(np.flip(threshold_mask[:base_peak_idx + 1]))
    nr_after = np.argmin(threshold_mask[base_peak_idx + 2:])
    return nr_before, nr_after


def _get_number_of_high_intensity_surounding_peaks(intensities: np.ndarray, mz: np.ndarray, mz_window: float) -> int:
    """
    辅助函数：计算最高峰周围高强度峰的总数（原代码逻辑）
    Args:
        intensities: 峰强度数组
        mz: m/z数组
        mz_window: m/z窗口大小
    Returns:
        高强度峰总数
    """
    base_peak_idx = intensities.argmax()

    # 筛选窗口内的强度
    intensities_in_window = _select_intensities_within_mz_window(intensities, mz, mz_window)

    # 计算前后高强度峰数量
    nr_before, nr_after = _get_peak_intens_neighbourhood(intensities_in_window)

    # 计算总数量
    base_peak_min_idx = base_peak_idx - nr_before
    base_peak_max_idx = base_peak_idx + nr_after
    return base_peak_max_idx - base_peak_min_idx + 1


def remove_profiled_spectra(spectrum: Optional[Spectrum], mz_window: float = 0.5) -> Optional[Spectrum]:
    """
    移除Profile类型谱图（原代码逻辑，复刻MZmine算法）
    判断规则：
        1. 谱图峰数量<3 → 保留
        2. 最高峰±0.5 m/z窗口内，满足强度>max/2的峰数量≥3 → 判定为Profile谱图，移除
        3. 否则保留
    Args:
        spectrum: 待判断的谱图对象
        mz_window: m/z窗口大小（默认0.5）
    Returns:
        非Profile谱图对象；Profile谱图/输入为空返回None
    """
    if spectrum is None:
        return None

    # 提取峰数据
    mz = spectrum.mz
    intensities = spectrum.intensities
    peak_count = len(mz)

    # 规则1：峰数量<3 → 保留
    if peak_count < 3:
        return spectrum

    # 计算高强度周围峰数量
    high_intensity_peak_count = _get_number_of_high_intensity_surounding_peaks(intensities, mz, mz_window)

    # 规则2：高强度峰数量≥3 → 移除
    if high_intensity_peak_count >= 3:
        logging.info(
            "移除Profile谱图：最高峰周围高强度峰数量=%d（≥3），InChIKey=%s",
            high_intensity_peak_count, spectrum.get("inchikey")
        )
        return None

    # 规则3：保留
    return spectrum


def filter_spectra_by_peak_count(spectra: List[Spectrum], max_peak_count: int = 300) -> List[Spectrum]:
    """
    过滤峰数量超过阈值的谱图（原代码逻辑：<300保留）
    Args:
        spectra: 待过滤的谱图列表
        max_peak_count: 最大峰数量阈值
    Returns:
        峰数量合规的谱图列表
    """
    logging.info("开始过滤峰数量>%d的谱图", max_peak_count)
    kept_spectra = []
    for spectrum in tqdm(spectra, desc="过滤峰数量"):
        peak_count = len(spectrum.mz)
        if peak_count < max_peak_count:
            kept_spectra.append(spectrum)
        else:
            logging.debug("移除谱图：峰数量=%d（>%d），InChIKey=%s",
                          peak_count, max_peak_count, spectrum.get("inchikey"))

    logging.info("峰数量过滤完成：保留 %d 个谱图（原 %d 个）",
                 len(kept_spectra), len(spectra))
    return kept_spectra


def add_massspecgym_identifier(spectra: List[Spectrum], prefix: str = "MassSpecGymID", digits: int = 7) -> List[
    Spectrum]:
    """
    为谱图添加标准化MassSpecGymID标识符（原代码逻辑）
    ID格式：{prefix}{序号:0{digits}d}（如MassSpecGymID0000001）
    Args:
        spectra: 待添加ID的谱图列表
        prefix: ID前缀
        digits: 序号数字位数（补零）
    Returns:
        添加ID后的谱图列表
    """
    logging.info("开始为 %d 个谱图添加MassSpecGymID（前缀：%s，位数：%d）",
                 len(spectra), prefix, digits)
    spectra_with_id = []

    for idx, spectrum_in in tqdm(enumerate(spectra), desc="添加标识符", total=len(spectra)):
        # 克隆谱图避免修改原对象
        spectrum = spectrum_in.clone()
        # 生成ID（序号从1开始，补零到指定位数）
        spectrum_id = f"{prefix}{idx + 1:0{digits}d}"
        spectrum.set("identifier", spectrum_id)
        spectra_with_id.append(spectrum)

    logging.info("标识符添加完成")
    return spectra_with_id


def save_spectra_to_mgf(spectra: List[Spectrum], file_path: str) -> None:
    """
    将谱图列表保存为MGF文件（带日志）
    Args:
        spectra: 待保存的谱图列表
        file_path: 输出文件路径
    Raises:
        ValueError: 谱图列表为空时抛出
    """
    if len(spectra) == 0:
        logging.critical("待保存的谱图列表为空，无法生成MGF文件：%s", file_path)
        raise ValueError(f"待保存的谱图列表为空：{file_path}")

    logging.info("开始保存 %d 个谱图到MGF文件：%s", len(spectra), file_path)
    save_as_mgf(spectra, file_path)
    logging.info("MGF文件保存完成：%s", file_path)


# ======================== 核心流程函数 ========================
def run_spectrum_post_processing() -> None:
    """
    执行完整的谱库后处理流程（与原代码步骤完全一致）
    流程：加载谱图 → 去重 → 移除Profile谱图 → 过滤峰数量 → 添加ID → 分步保存
    """
    # 1. 初始化日志
    setup_logging()

    try:
        # 2. 加载输入谱图
        cleaned_spectra = load_spectra_from_mgf(INPUT_MGF_FILE)
        logging.info("初始谱图数量：%d", len(cleaned_spectra))

        # 3. 移除重复谱图
        non_duplicate_spectra, removed_spectra = remove_duplicate_spectra(cleaned_spectra)
        logging.info("去重后谱图数量：%d（移除重复：%d）", len(non_duplicate_spectra), len(removed_spectra))

        # 4. 移除Profile谱图
        logging.info("开始移除Profile类型谱图（m/z窗口：%f）", MZ_WINDOW)
        non_profile_spectra = []
        for spectrum in tqdm(non_duplicate_spectra, desc="移除Profile谱图"):
            processed_spectrum = remove_profiled_spectra(spectrum, mz_window=MZ_WINDOW)
            if processed_spectrum is not None:
                non_profile_spectra.append(processed_spectrum)
        logging.info("移除Profile谱图完成：保留 %d 个谱图（原 %d 个）",
                     len(non_profile_spectra), len(non_duplicate_spectra))

        # 5. 保存去重+去Profile后的谱图（step2）
        save_spectra_to_mgf(non_profile_spectra, OUTPUT_FILE_STEP2)

        # 6. 过滤峰数量>300的谱图
        kept_spectra = filter_spectra_by_peak_count(non_profile_spectra, max_peak_count=MAX_PEAK_COUNT)

        # 7. 保存峰数量过滤后的谱图（step3）
        save_spectra_to_mgf(kept_spectra, OUTPUT_FILE_STEP3)

        # 8. 添加MassSpecGymID标识符
        spectra_with_id = add_massspecgym_identifier(kept_spectra, prefix=ID_PREFIX, digits=ID_DIGITS)

        # 9. 保存最终谱图（step4）
        save_spectra_to_mgf(spectra_with_id, OUTPUT_FILE_STEP4)

        # 10. 输出最终统计
        logging.info("\n===== 谱库后处理完成 ======")
        logging.info(f"初始谱图数量：{len(cleaned_spectra)}")
        logging.info(f"去重后数量：{len(non_duplicate_spectra)}")
        logging.info(f"去Profile后数量：{len(non_profile_spectra)}")
        logging.info(f"峰数量过滤后数量：{len(kept_spectra)}")
        logging.info(f"最终添加ID后数量：{len(spectra_with_id)}")
        logging.info(f"最终文件路径：{OUTPUT_FILE_STEP4}")
        logging.info(f"日志文件路径：{LOG_FILE}")

    except Exception as e:
        logging.critical("谱库后处理流程执行失败：%s", str(e), exc_info=True)
        raise


# ======================== 主运行入口 ========================
if __name__ == "__main__":
    try:
        run_spectrum_post_processing()
    except Exception as e:
        print(f"\n执行失败：{e}")
        exit(1)