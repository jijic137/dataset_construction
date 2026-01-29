import numpy as np
import os
import subprocess
import time
import pandas as pd
import csv
import re
from typing import List, Dict, Tuple, Optional

# 核心配置区 - 已适配现有环境，无需修改
CONFIG = {
    "SOURCE_MGF": r"E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/results_library_cleaning/cleaned_libraries_4.mgf",
    "PROCESSED_MGF": r"E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/results_library_cleaning/cleaned_libraries_5.mgf",
    "SIRIUS_WORK_DIR": r"C:\sirius",
    "MS_FILE_DIR": r"result_cleaning",
    "SIRIUS_OUT_FILE": r"result_cleaning_output\sirius_result.db",  # SIRIUS数据库文件路径
    "BATCH_SIZE": 5000,
    "PRINT_INTERVAL": 10000,
    "MAX_CORES": "6",
    "COOLDOWN_SECONDS": 30,
    "FILTER_EXCEL": r"result_cleaning_output\filtered_sirius_results.xlsx",
    "FINAL_TSV": r"E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/results_library_cleaning/extracted_filtered_data.tsv",
    "RUN_STEPS": {
        "FORMAT_DATASET": False,  # 已完成，跳过
        "SPLIT_MS": False,  # 已生成535个.ms文件，跳过
        "SIRIUS_PROCESS": False,  # 已手动生成TSV，无需重复调用SIRIUS
        "MERGE_RESULTS": True,  # 读取TSV并过滤高质量谱图（核心）
        "EXTRACT_FILTERED": True  # 提取MGF数据生成最终结果（最终步骤）
    }
}


def calculate_collision_energy(raw_ce: str, parent_mz: str) -> str:
    """智能解析碰撞能量(eV)，去除单位、处理Ramp范围/NCE归一化 → 修复：返回NaN而非空字符串"""
    try:
        raw_ce_str = str(raw_ce).strip()
        if not raw_ce_str or raw_ce_str.lower() == 'nan':
            return np.nan  # 修复1：空值返回np.nan，而非空字符串
        ramp_match = re.search(r'(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)', raw_ce_str)
        if ramp_match:
            start, end = float(ramp_match.group(1)), float(ramp_match.group(2))
            return f"{(start + end) / 2:.1f}"
        num_match = re.search(r'(\d+(?:\.\d+)?)', raw_ce_str)
        if not num_match:
            return np.nan  # 修复2：无数字匹配返回np.nan
        value = float(num_match.group(1))
        is_nce = "%" in raw_ce_str or "nominal" in raw_ce_str.lower()
        if is_nce and parent_mz:
            try:
                mz_val = float(parent_mz)
                return f"{value * (mz_val / 500.0):.1f}"
            except ValueError:
                return f"{value}"
        return f"{value}"
    except Exception:
        return np.nan  # 修复3：异常返回np.nan


def format_dataset(source_file: str, processed_file: str) -> None:
    """MGF峰强度开方处理"""
    if not os.path.exists(source_file):
        print(f"[ERROR] ❌ 原始MGF文件不存在: {source_file}")
        return
    os.makedirs(os.path.dirname(processed_file), exist_ok=True)
    with open(source_file, 'r', encoding='utf-8') as f_in, \
            open(processed_file, 'w', encoding='utf-8') as f_out:
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            if line[0].isdigit():
                parts = line.split()
                if len(parts) >= 2:
                    mz, intensity = parts[0], float(parts[1])
                    new_intensity = np.sqrt(intensity)
                    f_out.write(f"{mz} {new_intensity:.4f}\n")
            else:
                f_out.write(f"{line}\n")
                if line == "END IONS":
                    f_out.write("\n")
    print(f"[SUCCESS] ✅ MGF强度开方完成，输出: {processed_file}")


def split_ms(processed_mgf: str, ms_base_dir: str, sirius_out_base_dir: str) -> None:
    """将处理后的MGF拆分为SIRIUS专用.ms文件"""
    if not os.path.exists(processed_mgf):
        print(f"[ERROR] ❌ 处理后MGF文件不存在: {processed_mgf}")
        return
    count = 0
    in_spectrum = False
    metadata: Dict[str, str] = {}
    peaks: List[Tuple[str, str]] = []
    curr_sub_folder = ""
    os.makedirs(ms_base_dir, exist_ok=True)
    os.makedirs(sirius_out_base_dir, exist_ok=True)

    def write_ms_file(metadata: Dict[str, str], peaks: List[Tuple[str, str]], out_dir: str) -> None:
        identifier = metadata.get('IDENTIFIER', metadata.get('TITLE', 'Unknown'))
        safe_id = re.sub(r'[\\/*?:"<>|]', "_", identifier)
        file_path = os.path.join(out_dir, f"{safe_id}.ms")
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(f">compound {identifier}\n")
            if 'PARENT_MASS' in metadata:
                f.write(f">parentmass {metadata['PARENT_MASS']}\n")
            if 'ADDUCT' in metadata:
                f.write(f">ionization {metadata['ADDUCT']}\n")
            if 'INSTRUMENT_TYPE' in metadata:
                f.write(f">instrument {metadata['INSTRUMENT_TYPE']}\n")
            if 'FORMULA' in metadata:
                f.write(f">formula {metadata['FORMULA']}\n")
            if 'INCHIKEY' in metadata:
                f.write(f">InChIKey {metadata['INCHIKEY'][:14]}\n")
            if 'SMILES' in metadata:
                f.write(f">smiles {metadata['SMILES']}\n")
            f.write("\n>ms2peaks\n")
            for mz, intensity in peaks:
                f.write(f"{mz} {intensity}\n")

    with open(processed_mgf, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line == "BEGIN IONS":
                in_spectrum = True
                metadata, peaks = {}, []
            elif line == "END IONS":
                if in_spectrum:
                    if count % CONFIG["BATCH_SIZE"] == 0:
                        batch_idx = count // CONFIG["BATCH_SIZE"]
                        curr_sub_folder = os.path.join(ms_base_dir, f"sub_split_{batch_idx}")
                        os.makedirs(curr_sub_folder, exist_ok=True)
                    write_ms_file(metadata, peaks, curr_sub_folder)
                    count += 1
                    if count % CONFIG["PRINT_INTERVAL"] == 0:
                        print(f"[INFO] ⏳ 已拆分 {count} 条谱图")
                in_spectrum = False
            elif in_spectrum:
                if "=" in line:
                    key, value = line.split("=", 1)
                    metadata[key.strip().upper()] = value.strip()
                elif line[0].isdigit():
                    parts = line.split()
                    if len(parts) >= 2:
                        peaks.append((parts[0], parts[1]))
    print(f"[SUCCESS] ✅ MGF拆分完成，共生成 {count} 个.ms文件")


def sirius_process(work_dir: str, ms_dir: str, sirius_out_file: str) -> None:
    """调用SIRIUS 6.0.7计算分子式，适配--output为文件路径"""
    abs_ms_dir = os.path.join(work_dir, ms_dir)
    if not os.path.exists(abs_ms_dir):
        print(f"[ERROR] ❌ .ms文件目录不存在: {abs_ms_dir}")
        return
    abs_sirius_out_file = os.path.join(work_dir, sirius_out_file)
    os.makedirs(os.path.dirname(abs_sirius_out_file), exist_ok=True)
    sub_folders = sorted(
        [f for f in os.listdir(abs_ms_dir) if os.path.isdir(os.path.join(abs_ms_dir, f))],
        key=lambda x: int(x.split('_')[-1]) if '_' in x else 0
    )
    if not sub_folders:
        print(f"[ERROR] ❌ 未找到.ms文件子批次")
        return
    print(f"[INFO] 📂 扫描到 {len(sub_folders)} 个SIRIUS批次")
    for idx, folder in enumerate(sub_folders):
        batch_ms_dir = os.path.join(abs_ms_dir, folder)
        ms_files = [f for f in os.listdir(batch_ms_dir) if f.endswith('.ms')]
        if len(ms_files) == 0:
            print(f"[WARNING] ⚠️  批次 {folder} 无.ms文件，跳过")
            continue
        print(f"[INFO] 📄 批次 {folder} 检测到 {len(ms_files)} 个.ms文件")
        cmd = [
            "sirius", "--cores", CONFIG["MAX_CORES"],
            "--input", batch_ms_dir, "--output", abs_sirius_out_file,
            "formulas", "write-summaries"
        ]
        try:
            start_time = time.time()
            result = subprocess.run(
                cmd, shell=True, check=True,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT
            )
            cost_min = (time.time() - start_time) / 60
            print(f"[SUCCESS] ✅ 批次 {folder} 执行完成！耗时: {cost_min:.2f} 分钟")
            tsv_file = os.path.join(os.path.dirname(abs_sirius_out_file), "formula_identifications.tsv")
            if os.path.exists(tsv_file) and os.path.getsize(tsv_file) > 0:
                file_size = os.path.getsize(tsv_file) / 1024
                print(f"[SUCCESS] 📁 TSV文件生成: {tsv_file}（{file_size:.2f} KB）")
            else:
                print(f"[ERROR] ❌ 未检测到TSV文件")
            if result.stdout:
                try:
                    log = result.stdout.decode('utf-8', errors='ignore')
                    print(f"[INFO] 📜 SIRIUS日志: {log[:300]}...")
                except:
                    print(f"[INFO] 📜 SIRIUS日志：编码不兼容")
        except subprocess.CalledProcessError as e:
            print(f"[ERROR] ❌ 批次 {folder} 执行失败，错误码: {e.returncode}")
            if e.stdout:
                try:
                    err_log = e.stdout.decode('utf-8', errors='ignore')
                    print(f"[ERROR] 📜 错误日志: {err_log[:500]}...")
                except:
                    print(f"[ERROR] 📜 错误日志：编码不兼容")
        except Exception as e:
            print(f"[ERROR] ❌ 批次 {folder} 未知错误: {str(e)}")
        if idx < len(sub_folders) - 1:
            time.sleep(CONFIG["COOLDOWN_SECONDS"])
    final_tsv = os.path.join(os.path.dirname(abs_sirius_out_file), "formula_identifications.tsv")
    print(f"[SUCCESS] ✅ SIRIUS处理完成，TSV路径: {final_tsv}")


def process_data(input_tsv: str, output_excel: str) -> pd.DataFrame:
    """过滤explainedIntensity>0.5的高质量谱图，生成「MassSpecGymID+数字」格式的有效ID白名单（核心修复）"""
    import re  # 导入正则
    if not os.path.exists(input_tsv):
        print(f"[ERROR] ❌ TSV文件不存在: {input_tsv}")
        return pd.DataFrame()
    print(f"[INFO] 📖 读取SIRIUS结果TSV: {input_tsv}")
    df = pd.read_csv(input_tsv, sep='\t', encoding='utf-8')
    print(f"[INFO] 📊 原始数据行数: {len(df)}")
    if 'explainedIntensity' not in df.columns:
        print(f"[ERROR] ❌ 无explainedIntensity字段，过滤失败")
        return pd.DataFrame()
    filtered_df = df[df['explainedIntensity'] > 0.5].copy()
    print(f"[INFO] 📊 过滤后行数: {len(filtered_df)}")

    # 核心修复：从compound/mappingFeatureId中提取「MassSpecGymID+最后一段数字」
    def extract_standard_id(raw_id):
        raw_id = str(raw_id).strip()
        match_nums = re.findall(r'MassSpecGymID(\d+)', raw_id)  # 匹配所有MassSpecGymID后的数字
        if match_nums:
            return f"MassSpecGymID{match_nums[-1]}"  # 拼接为标准格式：MassSpecGymID+最后一段数字
        return "Unknown"

    # 生成标准有效ID（和MGF格式完全统一）
    if 'compound' in filtered_df.columns:
        filtered_df['valid_identifier'] = filtered_df['compound'].apply(extract_standard_id)
    elif 'mappingFeatureId' in filtered_df.columns:
        filtered_df['valid_identifier'] = filtered_df['mappingFeatureId'].apply(extract_standard_id)
    else:
        print(f"[ERROR] ❌ 无有效标识符字段(compound/mappingFeatureId)")
        return pd.DataFrame()

    # 过滤掉Unknown，去重
    filtered_df = filtered_df[filtered_df['valid_identifier'] != "Unknown"]
    filtered_df = filtered_df.drop_duplicates(subset=['valid_identifier'])
    print(f"[INFO] 📊 去重后有效ID数量: {len(filtered_df)}（格式：MassSpecGymID+数字）")
    os.makedirs(os.path.dirname(output_excel), exist_ok=True)
    # 移除encoding参数，to_excel不支持
    filtered_df.to_excel(output_excel, index=False, engine='openpyxl')
    print(f"[SUCCESS] ✅ 标准格式有效ID白名单生成: {output_excel}")
    return filtered_df


def merge_sirius_results(work_dir: str, sirius_out_file: str, filter_excel: str) -> None:
    """读取SIRIUS正确的分子式结果TSV，过滤高质量谱图（核心修复：正确路径+数据校验）"""
    # 关键：替换为SIRIUS生成的「分子式结果TSV」正确路径，包含explainedIntensity字段
    tsv_file = r"C:\sirius\result_cleaning_output\sirius_result.db\formula_identifications.tsv"
    # 三重校验：文件存在 + 大小>0 + 不是空文件
    if not os.path.exists(tsv_file):
        print(f"[ERROR] ❌ 正确的TSV文件不存在，请检查路径: {tsv_file}")
        return
    if os.path.getsize(tsv_file) < 100:  # 小于100字节判定为无有效数据
        print(f"[ERROR] ❌ TSV文件无有效数据，大小异常: {os.path.getsize(tsv_file)} 字节")
        return

    print(f"[INFO] 📂 找到SIRIUS分子式核心TSV文件，开始处理: {tsv_file}")
    all_dfs = []
    try:
        # 读取TSV文件（制表符分隔，utf-8编码，适配SIRIUS输出格式）
        df = pd.read_csv(tsv_file, sep='\t', encoding='utf-8')
        all_dfs.append(df)
        print(f"[INFO] ✅ 成功读取TSV文件，有效数据行数: {len(df)}")  # 应显示535行
    except Exception as e:
        print(f"[ERROR] ❌ 读取TSV文件失败，原因: {str(e)}")
        return

    if not all_dfs or len(all_dfs[0]) == 0:
        print(f"[ERROR] ❌ TSV文件中无有效数据，请重新执行SIRIUS命令")
        return

    # 合并结果（兼容多批次，单批次正常运行）
    merged_tsv = r"C:\sirius\result_cleaning_output\merged_formula_identifications.tsv"
    merged_df = pd.concat(all_dfs, ignore_index=True)
    merged_df.to_csv(merged_tsv, sep='\t', index=False, encoding='utf-8')
    print(f"[SUCCESS] ✅ TSV结果合并完成，保存为: {merged_tsv}（{len(merged_df)} 行）")

    # 执行过滤，生成有效ID白名单（含explainedIntensity>0.5过滤，步骤4核心）
    process_data(merged_tsv, filter_excel)


def extract_filtered_mgf(source_mgf: str, filter_excel: str, output_tsv: str) -> None:
    """MGF直接用原始IDENTIFIER（MassSpecGymID+数字），匹配标准格式白名单，带日志对比 → 全量核心修复"""
    if not os.path.exists(source_mgf):
        print(f"[ERROR] ❌ 原始MGF不存在: {source_mgf}")
        return
    if not os.path.exists(filter_excel):
        print(f"[ERROR] ❌ 过滤白名单不存在: {filter_excel}")
        return
    print(f"[INFO] 📖 加载标准格式有效ID白名单")
    filter_df = pd.read_excel(filter_excel, engine='openpyxl')
    if 'valid_identifier' not in filter_df.columns:
        print(f"[ERROR] ❌ 白名单无valid_identifier字段")
        return

    # 加载白名单ID（标准格式：MassSpecGymID+数字），打印前10个方便对比
    valid_ids = set(filter_df['valid_identifier'].astype(str).str.strip())
    valid_ids_list = list(valid_ids)[:10]
    print(f"[DEBUG] 📌 白名单前10个标准ID: {valid_ids_list}")
    print(f"[INFO] 📊 待匹配有效ID总数: {len(valid_ids)}")

    # 修复1：更新表头 → 新增inchi列、列名改为instrument_type、调整字段顺序
    headers = [
        "identifier", "mzs", "intensities", "smiles", "inchikey", "inchi",  # 新增inchi列
        "formula", "parent_mass", "precursor_mz", "adduct",
        "instrument_type", "collision_energy",  # 修复2：列名从instrument改为instrument_type
        "fold", "simulation_challenge"
    ]
    os.makedirs(os.path.dirname(output_tsv), exist_ok=True)
    count_processed, count_saved = 0, 0
    in_spectrum = False
    metadata, peaks = {}, []
    extracted_mgf_ids = []  # 记录MGF前10个ID，方便对比
    print(f"[INFO] 🔄 开始扫描MGF提取有效数据...")

    with open(output_tsv, 'w', newline='', encoding='utf-8') as tsv_f, \
            open(source_mgf, 'r', encoding='utf-8') as mgf_f:
        writer = csv.writer(tsv_f, delimiter='\t')
        writer.writerow(headers)
        for line in mgf_f:
            line = line.strip()
            if not line:
                continue
            if line == "BEGIN IONS":
                in_spectrum = True
                metadata, peaks = {}, []
                count_processed += 1
                if count_processed % CONFIG["PRINT_INTERVAL"] == 0:
                    print(f"[INFO] ⏳ 已扫描 {count_processed} 个谱图，提取 {count_saved} 个")
            elif line == "END IONS":
                if in_spectrum:
                    # 核心：MGF直接用原始IDENTIFIER（无需任何修改，已为标准格式）
                    curr_id = metadata.get('IDENTIFIER', metadata.get('TITLE', 'Unknown')).strip()
                    # 记录前10个MGF ID，方便对比
                    if len(extracted_mgf_ids) < 10 and curr_id != 'Unknown':
                        extracted_mgf_ids.append(curr_id)

                    # 直接匹配（两边都是MassSpecGymID+数字，格式完全统一）
                    if curr_id in valid_ids:
                        mzs = ",".join([p[0] for p in peaks])
                        intensities = ",".join([p[1] for p in peaks])

                        # 修复3：碰撞能量提取 → 传参优化，确保parent_mass有效
                        parent_mass = metadata.get('PARENT_MASS', '')
                        ce = calculate_collision_energy(
                            metadata.get('COLLISION_ENERGY', np.nan),  # 明确提取大写COLLISION_ENERGY
                            parent_mass
                        )

                        # 修复4：提取有效precursor_mz → 替换为MGF真实字段PRECURSOR_MZ，强制浮点转换
                        precursor_mz = metadata.get('PRECURSOR_MZ', '')
                        try:
                            precursor_mz = f"{float(precursor_mz):.3f}" if precursor_mz else np.nan
                        except (ValueError, TypeError):
                            precursor_mz = np.nan

                        # 修复5：提取InChI字段 → 从MGF中提取INCHI
                        inchi = metadata.get('INCHI', '')

                        # 修复6：parent_mass浮点转换，inchikey截取前14位（保留原有逻辑）
                        try:
                            parent_mass = f"{float(parent_mass):.6f}" if parent_mass else np.nan
                        except (ValueError, TypeError):
                            parent_mass = np.nan
                        inchikey = metadata.get('INCHIKEY', '')[:14] if metadata.get('INCHIKEY') else ''

                        # 写入数据行 → 按新表头顺序，补充inchi、使用instrument_type、写入有效precursor_mz
                        writer.writerow([
                            curr_id, mzs, intensities,
                            metadata.get('SMILES', ''), inchikey, inchi,  # 新增inchi数据
                            metadata.get('FORMULA', ''), parent_mass, precursor_mz,
                            metadata.get('ADDUCT', ''), metadata.get('INSTRUMENT_TYPE', ''),  # 对应instrument_type列
                            ce, metadata.get('FOLD', ''), ''
                        ])
                        count_saved += 1
                in_spectrum = False
            elif in_spectrum:
                if "=" in line:
                    key, value = line.split("=", 1)
                    metadata[key.strip().upper()] = value.strip()
                elif line[0].isdigit():
                    parts = line.split()
                    if len(parts) >= 2:
                        peaks.append((parts[0], parts[1]))

    # 打印MGF前10个ID，验证两边格式是否统一
    print(f"\n[DEBUG] 📌 MGF前10个原始ID: {extracted_mgf_ids}")
    print(f"\n[SUCCESS] ✅ MGF提取完成！")
    print(f"[INFO] 📊 总扫描谱图数: {count_processed} | 成功提取有效谱图数: {count_saved}")
    print(f"[INFO] 📁 最终结果文件: {output_tsv}")


def main():
    """主函数：按配置执行全流程"""
    work_dir = CONFIG["SIRIUS_WORK_DIR"]
    ms_abs_dir = os.path.join(work_dir, CONFIG["MS_FILE_DIR"])
    sirius_out_file = CONFIG["SIRIUS_OUT_FILE"]
    filter_excel_abs = os.path.join(work_dir, CONFIG["FILTER_EXCEL"])

    if CONFIG["RUN_STEPS"]["FORMAT_DATASET"]:
        print("\n" + "=" * 60 + " [步骤1] MGF峰强度开方 " + "=" * 60)
        format_dataset(CONFIG["SOURCE_MGF"], CONFIG["PROCESSED_MGF"])
    if CONFIG["RUN_STEPS"]["SPLIT_MS"]:
        print("\n" + "=" * 60 + " [步骤2] 拆分MGF为.ms文件 " + "=" * 60)
        split_ms(CONFIG["PROCESSED_MGF"], ms_abs_dir, os.path.dirname(os.path.join(work_dir, sirius_out_file)))
    if CONFIG["RUN_STEPS"]["SIRIUS_PROCESS"]:
        print("\n" + "=" * 60 + " [步骤3] 调用SIRIUS计算分子式 " + "=" * 60)
        sirius_process(work_dir, CONFIG["MS_FILE_DIR"], sirius_out_file)
    if CONFIG["RUN_STEPS"]["MERGE_RESULTS"]:
        print("\n" + "=" * 60 + " [步骤4] 过滤高质量谱图 " + "=" * 60)
        merge_sirius_results(work_dir, sirius_out_file, filter_excel_abs)
    if CONFIG["RUN_STEPS"]["EXTRACT_FILTERED"]:
        print("\n" + "=" * 60 + " [步骤5] 提取数据生成最终结果 " + "=" * 60)
        extract_filtered_mgf(CONFIG["SOURCE_MGF"], filter_excel_abs, CONFIG["FINAL_TSV"])

    print("\n" + "=" * 80)
    print(f"[FINISH] 🎉 全流程执行完成！最终结果文件：{CONFIG['FINAL_TSV']}")
    print("=" * 80)


if __name__ == "__main__":
    # 依赖包检测
    try:
        pd.read_excel("test.xlsx", engine='openpyxl')
    except ImportError:
        print(f"[WARNING] ⚠️  缺少依赖包，执行以下命令安装：")
        print(f"pip install pandas openpyxl numpy")
        exit(1)
    except FileNotFoundError:
        pass
    # 执行主流程
    main()