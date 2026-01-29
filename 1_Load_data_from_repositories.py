#!/usr/bin/env python
# coding: utf-8

"""
质谱数据库处理脚本
功能说明：
1. 处理Corinna Bruns库：过滤掉其中的合并光谱（spectype为None的光谱保留）；
2. 下载GNPS公开质谱库文件；
3. 合并多个来源的质谱库（MassBank/MoNA/Corinna Bruns/GNPS）并导出为MGF格式。

数据来源说明（下载时间：2024-05-13）：
- GNPS: https://gnps-external.ucsd.edu/gnpslibrary
- Mona: https://mona.fiehnlab.ucdavis.edu/downloads (下载"LC-MS Spectra"库)
- MassBank: https://github.com/MassBank/MassBank-data/releases (版本：2023.11)
- Corinna Bruns Library: https://zenodo.org/records/11163381 (DOI: 10.26434/chemrxiv-2024-l1tqh)
"""

# ======================== 常量定义（配置区） ========================
# 原始库文件存储根目录
RAW_LIBRARY_FOLDER = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries"
# 全局统一文件编码（仅在open文件时使用，不传给matchms函数）
FILE_ENCODING = "utf-8"

# Corinna Bruns库文件列表（需过滤合并光谱）
CORINNA_BRUNS_FILES = (
    "20231031_nihnp_library_neg_all_lib_MSn.mgf",
    "20231130_mcescaf_library_neg_all_lib_MSn.mgf",
    "20231130_otavapep_library_neg_all_lib_MSn.mgf",
    "20240411_mcebio_library_neg_all_lib_MSn.mgf",
    "20231031_nihnp_library_pos_all_lib_MSn.mgf",
    "20231130_mcescaf_library_pos_all_lib_MSn.mgf",
    "20231130_otavapep_library_pos_all_lib_MSn.mgf",
    "20240411_mcebio_library_pos_all_lib_MSn.mgf"
)

# GNPS库文件列表（需下载）
GNPS_FILES = (
    "GNPS-COLLECTIONS-PESTICIDES-NEGATIVE.mgf",
    "GNPS-COLLECTIONS-PESTICIDES-POSITIVE.mgf",
    # "MONA.mgf",
    # "HMDB.mgf",
    # "MASSBANK.mgf"
)

# 待合并的基础库文件（MassBank/MoNA/Corinna Bruns）
BASE_MERGE_FILES = (
    "MassBank_NIST.msp",
    "MoNA-export-LC-MS_Spectra.msp",
    "ms2_spectra_corinna.mgf"
)

# ======================== 依赖库导入 ========================
import os
import sys
import requests
from tqdm import tqdm
from matchms.importing import load_from_mgf, load_spectra
from matchms.exporting import save_as_mgf
import matchms

# ======================== 功能函数 ========================
def process_corinna_bruns_library(raw_lib_folder: str) -> None:
    """处理Corinna Bruns库：彻底移除encoding参数，统一open文件对象"""
    corinna_bruns_spectra = []

    for file_name in CORINNA_BRUNS_FILES:
        file_path = os.path.join(raw_lib_folder, file_name)
        if not os.path.isfile(file_path):
            print(f"警告：Corinna Bruns库文件不存在/非有效文件，跳过 → {file_path}")
            continue

        try:
            # 核心：open指定编码，传文件对象给load_from_mgf（不传encoding参数）
            with open(file_path, "r", encoding=FILE_ENCODING) as f:
                spectra = list(load_from_mgf(f))

            # 过滤spectype为None的光谱
            valid_spectra = [s for s in spectra if s.get("spectype") is None]
            corinna_bruns_spectra.extend(valid_spectra)
            print(f"✅ {file_name} 处理完成，保留光谱数：{len(valid_spectra)}")
        except Exception as e:
            print(f"❌ 处理Corinna Bruns文件 {file_name} 失败 → {str(e)}")
            continue

    # 保存结果：open指定编码，传文件对象给save_as_mgf（不传encoding参数）
    if corinna_bruns_spectra:
        output_path = os.path.join(raw_lib_folder, "ms2_spectra_corinna.mgf")
        with open(output_path, "w", encoding=FILE_ENCODING) as f:
            save_as_mgf(corinna_bruns_spectra, f)
        print(f"\n📌 Corinna Bruns库处理完成，结果保存至：{output_path}")
        print(f"📊 过滤后保留总光谱数量：{len(corinna_bruns_spectra)}")
    else:
        print("\n⚠️  警告：Corinna Bruns库过滤后无有效光谱数据，跳过保存")


def download_gnps_libraries(raw_lib_folder: str) -> None:
    """下载GNPS库文件：功能无修改"""
    os.makedirs(raw_lib_folder, exist_ok=True)

    for file_name in GNPS_FILES:
        gnps_url = f"https://external.gnps2.org/gnpslibrary/{file_name}"
        save_path = os.path.join(raw_lib_folder, file_name)

        if os.path.isfile(save_path) and os.path.getsize(save_path) > 0:
            print(f"✅ {file_name} 已存在且非空，跳过下载")
            continue

        try:
            response = requests.get(gnps_url, stream=True, timeout=60)
            response.raise_for_status()
            total_size = int(response.headers.get("content-length", 0))
            with open(save_path, 'wb') as f, tqdm(
                    desc=f"下载 {file_name}",
                    total=total_size,
                    unit='B',
                    unit_scale=True,
                    unit_divisor=1024,
                    leave=True
            ) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))
            print(f"✅ 成功下载：{file_name} | 保存路径：{save_path}")
        except requests.exceptions.RequestException as e:
            print(f"❌ 下载失败：{file_name} | 错误信息：{str(e)}")
            if os.path.exists(save_path):
                os.remove(save_path)
            continue


def merge_all_libraries(raw_lib_folder: str) -> None:
    """合并质谱库：核心修复——移除所有encoding参数，统一open文件对象"""
    merged_spectra = []
    merge_file_list = BASE_MERGE_FILES + GNPS_FILES
    total_files = len(merge_file_list)

    for idx, file_name in enumerate(merge_file_list):
        file_path = os.path.join(raw_lib_folder, file_name)
        # 进度条格式化
        progress = f"合并质谱库文件:  {int((idx/total_files)*100)}%|{'█'*idx}{' '*(total_files-idx)}| {idx}/{total_files}"
        sys.stdout.write(f"\r{progress}")
        sys.stdout.flush()

        if not os.path.isfile(file_path):
            print(f"\n⚠️  警告：文件不存在/非有效文件，跳过 → {file_path}")
            continue

        try:
            # ========== 核心修复：彻底移除encoding参数，统一open文件对象 ==========
            if file_path.endswith(".mgf"):
                # MGF：open指定编码，传文件对象（生成器遍历，低内存）
                f = open(file_path, "r", encoding=FILE_ENCODING)
                spectrum_generator = load_from_mgf(f)
            elif file_path.endswith(".msp"):
                # MSP：直接传路径（无encoding参数问题）
                spectrum_generator = load_spectra(file_path, metadata_harmonization=False)
            else:
                spectrum_generator = load_spectra(file_path, metadata_harmonization=False)

            # 遍历生成器（提速+低内存）
            valid_count = 0
            for spectrum in spectrum_generator:
                if spectrum is not None:
                    merged_spectra.append(spectrum)
                    valid_count += 1

            # 关闭MGF文件对象（避免资源泄露）
            if file_path.endswith(".mgf"):
                f.close()

            print(f"\n✅ 加载 {file_name} 完成 | 有效光谱数：{valid_count}")

        except Exception as e:
            print(f"\n❌ 错误：处理文件 {file_name} 失败 → {str(e)}")
            continue

    # 最终进度条
    final_progress = f"合并质谱库文件:  100%|{'█'*total_files}| {total_files}/{total_files}"
    sys.stdout.write(f"\r{final_progress}\n")
    sys.stdout.flush()

    # 保存合并结果：open指定编码，传文件对象（不传encoding参数）
    if merged_spectra:
        output_path = os.path.join(raw_lib_folder, "merged_libraries.mgf")
        with open(output_path, "w", encoding=FILE_ENCODING) as f:
            save_as_mgf(merged_spectra, f)
        print(f"\n📌 所有库合并完成，结果保存至：{output_path}")
        print(f"📊 合并后总有效光谱数量：{len(merged_spectra)}")
    else:
        print("\n⚠️  警告：合并后无有效光谱数据，跳过保存")


# ======================== 主程序入口 ========================
if __name__ == "__main__":
    try:
        print("="*50)
        print("🚀 启动质谱库处理程序")
        print(f"📂 原始库存储目录：{RAW_LIBRARY_FOLDER}")
        print(f"🔤 全局文件编码：{FILE_ENCODING}")
        print(f"🔍 当前matchms版本：{matchms.__version__}")
        print("="*50)

        # 步骤1：处理Corinna Bruns库（取消注释启用）
        # process_corinna_bruns_library(RAW_LIBRARY_FOLDER)

        # 步骤2：下载GNPS库文件（取消注释启用）
        # download_gnps_libraries(RAW_LIBRARY_FOLDER)

        # 步骤3：合并所有质谱库（默认启用）
        merge_all_libraries(RAW_LIBRARY_FOLDER)

        print("\n" + "="*50)
        print("✅ 所有质谱库处理流程执行完成！")
        print("="*50)
    except Exception as e:
        print(f"\n" + "="*50)
        print(f"❌ 程序执行失败：{str(e)}")
        print("="*50)
        raise