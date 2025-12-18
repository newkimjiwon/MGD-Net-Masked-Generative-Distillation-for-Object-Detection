"""
MGD vs Baseline 비교 표 생성 (LaTeX, Markdown, CSV)

논문 및 문서용 표 생성:
1. LaTeX 표 (논문용)
2. Markdown 표 (README용)
3. CSV 표 (Excel/Sheets용)
"""

import pandas as pd
from pathlib import Path

# 출력 디렉토리
OUTPUT_DIR = Path("5_comparison/tables")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("MGD vs Baseline Table Generator")
print("=" * 80)


def load_data():
    """데이터 로드"""
    # Threshold tuning 결과
    mgd_threshold = pd.read_csv("mgd_threshold_tuning.csv")
    baseline_threshold = pd.read_csv("baseline_threshold_tuning.csv")
    
    # 학습 결과
    mgd_training = pd.read_csv("4_runs/detect/yolo11s_mgd_lambda5_mask40_optimized/mask_results.csv")
    mgd_training.columns = mgd_training.columns.str.strip()
    
    baseline_training = pd.read_csv("4_runs/detect/yolo11s_baseline_50/base_results.csv")
    baseline_training.columns = baseline_training.columns.str.strip()
    
    return mgd_threshold, baseline_threshold, mgd_training, baseline_training


def create_main_results_table(mgd_threshold, baseline_threshold, mgd_training, baseline_training):
    """메인 결과 비교 표"""
    print("\n[1/5] Creating main results comparison table...")
    
    # 최적 설정 찾기
    mgd_iou5 = mgd_threshold[mgd_threshold['iou_threshold'] == 0.5]
    baseline_iou5 = baseline_threshold[baseline_threshold['iou_threshold'] == 0.5]
    
    mgd_best = mgd_iou5.loc[mgd_iou5['mAP50-95'].idxmax()]
    baseline_best = baseline_iou5.loc[baseline_iou5['mAP50-95'].idxmax()]
    
    # 학습 최종 결과
    mgd_train_final = mgd_training.iloc[-1]
    baseline_train_final = baseline_training.iloc[-1]
    
    # DataFrame 생성
    data = {
        'Metric': ['Precision', 'Recall', 'mAP@0.5', 'mAP@0.5:0.95', 'Conf Threshold'],
        'Baseline (Default)': [
            f"{baseline_train_final['metrics/precision(B)']:.3f}",
            f"{baseline_train_final['metrics/recall(B)']:.3f}",
            f"{baseline_train_final['metrics/mAP50(B)']:.3f}",
            f"{baseline_train_final['metrics/mAP50-95(B)']:.3f}",
            "0.25"
        ],
        'MGD (Default)': [
            f"{mgd_train_final['metrics/precision(B)']:.3f}",
            f"{mgd_train_final['metrics/recall(B)']:.3f}",
            f"{mgd_train_final['metrics/mAP50(B)']:.3f}",
            f"{mgd_train_final['metrics/mAP50-95(B)']:.3f}",
            "0.25"
        ],
        'Δ (%)': [
            f"{(mgd_train_final['metrics/precision(B)'] - baseline_train_final['metrics/precision(B)'])*100:+.1f}",
            f"{(mgd_train_final['metrics/recall(B)'] - baseline_train_final['metrics/recall(B)'])*100:+.1f}",
            f"{(mgd_train_final['metrics/mAP50(B)'] - baseline_train_final['metrics/mAP50(B)'])*100:+.1f}",
            f"{(mgd_train_final['metrics/mAP50-95(B)'] - baseline_train_final['metrics/mAP50-95(B)'])*100:+.1f}",
            "-"
        ],
        'Baseline (Tuned)': [
            f"{baseline_best['precision']:.3f}",
            f"{baseline_best['recall']:.3f}",
            f"{baseline_best['mAP50']:.3f}",
            f"{baseline_best['mAP50-95']:.3f}",
            f"{baseline_best['conf_threshold']:.2f}"
        ],
        'MGD (Tuned)': [
            f"{mgd_best['precision']:.3f}",
            f"{mgd_best['recall']:.3f}",
            f"{mgd_best['mAP50']:.3f}",
            f"{mgd_best['mAP50-95']:.3f}",
            f"{mgd_best['conf_threshold']:.2f}"
        ],
        'Δ (%).1': [
            f"{(mgd_best['precision'] - baseline_best['precision'])*100:+.1f}",
            f"{(mgd_best['recall'] - baseline_best['recall'])*100:+.1f}",
            f"{(mgd_best['mAP50'] - baseline_best['mAP50'])*100:+.1f}",
            f"{(mgd_best['mAP50-95'] - baseline_best['mAP50-95'])*100:+.1f}",
            "-"
        ]
    }
    
    df = pd.DataFrame(data)
    
    # CSV 저장
    df.to_csv(OUTPUT_DIR / '1_main_results.csv', index=False)
    print(f"   Saved: {OUTPUT_DIR / '1_main_results.csv'}")
    
    # Markdown 저장
    with open(OUTPUT_DIR / '1_main_results.md', 'w', encoding='utf-8') as f:
        f.write("# Main Results Comparison\n\n")
        f.write("## Default Settings (Conf=0.25)\n\n")
        f.write("| Metric | Baseline (Default) | MGD (Default) | Δ (%) |\n")
        f.write("|--------|-------------------|---------------|-------|\n")
        for _, row in df.iterrows():
            f.write(f"| {row['Metric']} | {row['Baseline (Default)']} | {row['MGD (Default)']} | {row['Δ (%)']} |\n")
        f.write("\n\n## Optimized Settings (Threshold Tuning)\n\n")
        f.write("| Metric | Baseline (Tuned) | MGD (Tuned) | Δ (%) |\n")
        f.write("|--------|------------------|-------------|-------|\n")
        for _, row in df.iterrows():
            f.write(f"| {row['Metric']} | {row['Baseline (Tuned)']} | {row['MGD (Tuned)']} | {row['Δ (%).1']} |\n")
    print(f"   Saved: {OUTPUT_DIR / '1_main_results.md'}")
    
    # LaTeX 저장
    with open(OUTPUT_DIR / '1_main_results.tex', 'w', encoding='utf-8') as f:
        f.write("% Main Results Comparison Table\n")
        f.write("\\begin{table}[htbp]\n")
        f.write("\\centering\n")
        f.write("\\caption{Performance Comparison: MGD vs Baseline}\n")
        f.write("\\label{tab:main_results}\n")
        f.write("\\begin{tabular}{l|ccc|ccc}\n")
        f.write("\\hline\n")
        f.write("\\multirow{2}{*}{\\textbf{Metric}} & \\multicolumn{3}{c|}{\\textbf{Default (Conf=0.25)}} & \\multicolumn{3}{c}{\\textbf{Optimized (Tuned)}} \\\\\n")
        f.write("& Baseline & MGD & $\\Delta$ (\\%) & Baseline & MGD & $\\Delta$ (\\%) \\\\\n")
        f.write("\\hline\n")
        
        for idx, row in df.iterrows():
            if row['Metric'] != 'Conf Threshold':
                f.write(f"{row['Metric']} & {row['Baseline (Default)']} & {row['MGD (Default)']} & {row['Δ (%)']} & ")
                f.write(f"{row['Baseline (Tuned)']} & {row['MGD (Tuned)']} & {row['Δ (%).1']} \\\\\n")
        
        f.write("\\hline\n")
        f.write(f"Optimal Conf & - & - & - & {baseline_best['conf_threshold']:.2f} & {mgd_best['conf_threshold']:.2f} & - \\\\\n")
        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")
    print(f"   Saved: {OUTPUT_DIR / '1_main_results.tex'}")


def create_threshold_tuning_table(mgd_threshold, baseline_threshold):
    """Threshold tuning 상세 결과 표"""
    print("\n[2/5] Creating threshold tuning detailed table...")
    
    # IoU 0.5만 필터링
    mgd_iou5 = mgd_threshold[mgd_threshold['iou_threshold'] == 0.5].sort_values('conf_threshold')
    baseline_iou5 = baseline_threshold[baseline_threshold['iou_threshold'] == 0.5].sort_values('conf_threshold')
    
    # 데이터 결합
    data = []
    for _, mgd_row in mgd_iou5.iterrows():
        conf = mgd_row['conf_threshold']
        baseline_row = baseline_iou5[baseline_iou5['conf_threshold'] == conf].iloc[0]
        
        data.append({
            'Conf': f"{conf:.2f}",
            'Baseline Precision': f"{baseline_row['precision']:.3f}",
            'MGD Precision': f"{mgd_row['precision']:.3f}",
            'Baseline Recall': f"{baseline_row['recall']:.3f}",
            'MGD Recall': f"{mgd_row['recall']:.3f}",
            'Baseline mAP50': f"{baseline_row['mAP50']:.3f}",
            'MGD mAP50': f"{mgd_row['mAP50']:.3f}",
            'Baseline mAP50-95': f"{baseline_row['mAP50-95']:.3f}",
            'MGD mAP50-95': f"{mgd_row['mAP50-95']:.3f}"
        })
    
    df = pd.DataFrame(data)
    
    # CSV 저장
    df.to_csv(OUTPUT_DIR / '2_threshold_tuning_detail.csv', index=False)
    print(f"   Saved: {OUTPUT_DIR / '2_threshold_tuning_detail.csv'}")
    
    # Markdown 저장
    with open(OUTPUT_DIR / '2_threshold_tuning_detail.md', 'w', encoding='utf-8') as f:
        f.write("# Threshold Tuning Detailed Results (IoU=0.5)\n\n")
        f.write("| Conf | Baseline Precision | MGD Precision | Baseline Recall | MGD Recall | Baseline mAP50 | MGD mAP50 | Baseline mAP50-95 | MGD mAP50-95 |\n")
        f.write("|------|-------------------|---------------|----------------|------------|----------------|-----------|------------------|--------------|\n")
        for _, row in df.iterrows():
            f.write(f"| {row['Conf']} | {row['Baseline Precision']} | {row['MGD Precision']} | {row['Baseline Recall']} | {row['MGD Recall']} | {row['Baseline mAP50']} | {row['MGD mAP50']} | {row['Baseline mAP50-95']} | {row['MGD mAP50-95']} |\n")
    print(f"   Saved: {OUTPUT_DIR / '2_threshold_tuning_detail.md'}")
    
    # LaTeX 저장
    with open(OUTPUT_DIR / '2_threshold_tuning_detail.tex', 'w', encoding='utf-8') as f:
        f.write("% Threshold Tuning Detailed Results\n")
        f.write("\\begin{table}[htbp]\n")
        f.write("\\centering\n")
        f.write("\\caption{Threshold Tuning Results (IoU=0.5)}\n")
        f.write("\\label{tab:threshold_tuning}\n")
        f.write("\\small\n")
        f.write("\\begin{tabular}{c|cc|cc|cc|cc}\n")
        f.write("\\hline\n")
        f.write("\\multirow{2}{*}{\\textbf{Conf}} & \\multicolumn{2}{c|}{\\textbf{Precision}} & \\multicolumn{2}{c|}{\\textbf{Recall}} & ")
        f.write("\\multicolumn{2}{c|}{\\textbf{mAP@0.5}} & \\multicolumn{2}{c}{\\textbf{mAP@0.5:0.95}} \\\\\n")
        f.write("& Base & MGD & Base & MGD & Base & MGD & Base & MGD \\\\\n")
        f.write("\\hline\n")
        
        for _, row in df.iterrows():
            f.write(f"{row['Conf']} & {row['Baseline Precision']} & {row['MGD Precision']} & ")
            f.write(f"{row['Baseline Recall']} & {row['MGD Recall']} & ")
            f.write(f"{row['Baseline mAP50']} & {row['MGD mAP50']} & ")
            f.write(f"{row['Baseline mAP50-95']} & {row['MGD mAP50-95']} \\\\\n")
        
        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")
    print(f"   Saved: {OUTPUT_DIR / '2_threshold_tuning_detail.tex'}")


def create_training_summary_table(mgd_training, baseline_training):
    """학습 과정 요약 표"""
    print("\n[3/5] Creating training summary table...")
    
    # 주요 epoch 선택 (1, 10, 20, 30, 40, 50)
    epochs = [1, 10, 20, 30, 40, 50]
    
    data = []
    for epoch in epochs:
        baseline_row = baseline_training[baseline_training['epoch'] == epoch].iloc[0]
        mgd_row = mgd_training[mgd_training['epoch'] == epoch].iloc[0]
        
        data.append({
            'Epoch': epoch,
            'Baseline Precision': f"{baseline_row['metrics/precision(B)']:.3f}",
            'MGD Precision': f"{mgd_row['metrics/precision(B)']:.3f}",
            'Baseline Recall': f"{baseline_row['metrics/recall(B)']:.3f}",
            'MGD Recall': f"{mgd_row['metrics/recall(B)']:.3f}",
            'Baseline mAP50-95': f"{baseline_row['metrics/mAP50-95(B)']:.3f}",
            'MGD mAP50-95': f"{mgd_row['metrics/mAP50-95(B)']:.3f}"
        })
    
    df = pd.DataFrame(data)
    
    # CSV 저장
    df.to_csv(OUTPUT_DIR / '3_training_summary.csv', index=False)
    print(f"   Saved: {OUTPUT_DIR / '3_training_summary.csv'}")
    
    # Markdown 저장
    with open(OUTPUT_DIR / '3_training_summary.md', 'w', encoding='utf-8') as f:
        f.write("# Training Progress Summary\n\n")
        f.write("| Epoch | Baseline Precision | MGD Precision | Baseline Recall | MGD Recall | Baseline mAP50-95 | MGD mAP50-95 |\n")
        f.write("|-------|-------------------|---------------|----------------|------------|------------------|--------------|\n")
        for _, row in df.iterrows():
            f.write(f"| {row['Epoch']} | {row['Baseline Precision']} | {row['MGD Precision']} | {row['Baseline Recall']} | {row['MGD Recall']} | {row['Baseline mAP50-95']} | {row['MGD mAP50-95']} |\n")
    print(f"   Saved: {OUTPUT_DIR / '3_training_summary.md'}")
    
    # LaTeX 저장
    with open(OUTPUT_DIR / '3_training_summary.tex', 'w', encoding='utf-8') as f:
        f.write("% Training Progress Summary\n")
        f.write("\\begin{table}[htbp]\n")
        f.write("\\centering\n")
        f.write("\\caption{Training Progress at Key Epochs}\n")
        f.write("\\label{tab:training_summary}\n")
        f.write("\\begin{tabular}{c|cc|cc|cc}\n")
        f.write("\\hline\n")
        f.write("\\multirow{2}{*}{\\textbf{Epoch}} & \\multicolumn{2}{c|}{\\textbf{Precision}} & ")
        f.write("\\multicolumn{2}{c|}{\\textbf{Recall}} & \\multicolumn{2}{c}{\\textbf{mAP@0.5:0.95}} \\\\\n")
        f.write("& Base & MGD & Base & MGD & Base & MGD \\\\\n")
        f.write("\\hline\n")
        
        for _, row in df.iterrows():
            f.write(f"{row['Epoch']} & {row['Baseline Precision']} & {row['MGD Precision']} & ")
            f.write(f"{row['Baseline Recall']} & {row['MGD Recall']} & ")
            f.write(f"{row['Baseline mAP50-95']} & {row['MGD mAP50-95']} \\\\\n")
        
        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")
    print(f"   Saved: {OUTPUT_DIR / '3_training_summary.tex'}")


def create_sweet_spot_table(mgd_threshold, baseline_threshold):
    """Sweet Spot 비교 표"""
    print("\n[4/5] Creating sweet spot comparison table...")
    
    mgd_iou5 = mgd_threshold[mgd_threshold['iou_threshold'] == 0.5]
    baseline_iou5 = baseline_threshold[baseline_threshold['iou_threshold'] == 0.5]
    
    # 각 메트릭별 최적값
    metrics = ['precision', 'recall', 'mAP50', 'mAP50-95']
    
    data = []
    for metric in metrics:
        baseline_best = baseline_iou5.loc[baseline_iou5[metric].idxmax()]
        mgd_best = mgd_iou5.loc[mgd_iou5[metric].idxmax()]
        
        data.append({
            'Metric': metric.replace('mAP50-95', 'mAP@0.5:0.95').replace('mAP50', 'mAP@0.5').capitalize(),
            'Baseline Conf': f"{baseline_best['conf_threshold']:.2f}",
            'Baseline Value': f"{baseline_best[metric]:.3f}",
            'MGD Conf': f"{mgd_best['conf_threshold']:.2f}",
            'MGD Value': f"{mgd_best[metric]:.3f}",
            'Δ (%)': f"{(mgd_best[metric] - baseline_best[metric])*100:+.1f}"
        })
    
    df = pd.DataFrame(data)
    
    # CSV 저장
    df.to_csv(OUTPUT_DIR / '4_sweet_spot_comparison.csv', index=False)
    print(f"   Saved: {OUTPUT_DIR / '4_sweet_spot_comparison.csv'}")
    
    # Markdown 저장
    with open(OUTPUT_DIR / '4_sweet_spot_comparison.md', 'w', encoding='utf-8') as f:
        f.write("# Sweet Spot Comparison by Metric\n\n")
        f.write("| Metric | Baseline Conf | Baseline Value | MGD Conf | MGD Value | Δ (%) |\n")
        f.write("|--------|---------------|----------------|----------|-----------|-------|\n")
        for _, row in df.iterrows():
            f.write(f"| {row['Metric']} | {row['Baseline Conf']} | {row['Baseline Value']} | {row['MGD Conf']} | {row['MGD Value']} | {row['Δ (%)']} |\n")
    print(f"   Saved: {OUTPUT_DIR / '4_sweet_spot_comparison.md'}")
    
    # LaTeX 저장
    with open(OUTPUT_DIR / '4_sweet_spot_comparison.tex', 'w', encoding='utf-8') as f:
        f.write("% Sweet Spot Comparison\n")
        f.write("\\begin{table}[htbp]\n")
        f.write("\\centering\n")
        f.write("\\caption{Optimal Confidence Threshold by Metric}\n")
        f.write("\\label{tab:sweet_spot}\n")
        f.write("\\begin{tabular}{l|cc|cc|c}\n")
        f.write("\\hline\n")
        f.write("\\multirow{2}{*}{\\textbf{Metric}} & \\multicolumn{2}{c|}{\\textbf{Baseline}} & ")
        f.write("\\multicolumn{2}{c|}{\\textbf{MGD}} & \\multirow{2}{*}{\\textbf{$\\Delta$ (\\%)}} \\\\\n")
        f.write("& Conf & Value & Conf & Value & \\\\\n")
        f.write("\\hline\n")
        
        for _, row in df.iterrows():
            f.write(f"{row['Metric']} & {row['Baseline Conf']} & {row['Baseline Value']} & ")
            f.write(f"{row['MGD Conf']} & {row['MGD Value']} & {row['Δ (%)']} \\\\\n")
        
        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")
    print(f"   Saved: {OUTPUT_DIR / '4_sweet_spot_comparison.tex'}")


def create_key_findings_table(mgd_threshold, baseline_threshold):
    """핵심 발견 요약 표"""
    print("\n[5/5] Creating key findings summary table...")
    
    mgd_iou5 = mgd_threshold[mgd_threshold['iou_threshold'] == 0.5]
    baseline_iou5 = baseline_threshold[baseline_threshold['iou_threshold'] == 0.5]
    
    # Baseline sweet spot (mAP50 최대)
    baseline_sweet = baseline_iou5.loc[baseline_iou5['mAP50'].idxmax()]
    # MGD sweet spot (mAP50-95 최대)
    mgd_sweet = mgd_iou5.loc[mgd_iou5['mAP50-95'].idxmax()]
    
    # Conf 0.4에서 비교
    baseline_04 = baseline_iou5[baseline_iou5['conf_threshold'] == 0.4].iloc[0]
    mgd_04 = mgd_iou5[mgd_iou5['conf_threshold'] == 0.4].iloc[0]
    
    data = {
        'Finding': [
            'Baseline Sweet Spot',
            'MGD Sweet Spot',
            'Precision at Conf=0.4',
            'Recall at Conf=0.4',
            'mAP@0.5 at Conf=0.4',
            'mAP@0.5:0.95 at Conf=0.4'
        ],
        'Baseline': [
            f"Conf={baseline_sweet['conf_threshold']:.2f}, mAP50={baseline_sweet['mAP50']:.3f}",
            '-',
            f"{baseline_04['precision']:.3f}",
            f"{baseline_04['recall']:.3f}",
            f"{baseline_04['mAP50']:.3f}",
            f"{baseline_04['mAP50-95']:.3f}"
        ],
        'MGD': [
            '-',
            f"Conf={mgd_sweet['conf_threshold']:.2f}, mAP50-95={mgd_sweet['mAP50-95']:.3f}",
            f"{mgd_04['precision']:.3f}",
            f"{mgd_04['recall']:.3f}",
            f"{mgd_04['mAP50']:.3f}",
            f"{mgd_04['mAP50-95']:.3f}"
        ],
        'Advantage': [
            'Baseline',
            'MGD',
            'MGD' if mgd_04['precision'] > baseline_04['precision'] else 'Baseline',
            'Baseline' if baseline_04['recall'] > mgd_04['recall'] else 'MGD',
            'Baseline' if baseline_04['mAP50'] > mgd_04['mAP50'] else 'MGD',
            'MGD' if mgd_04['mAP50-95'] > baseline_04['mAP50-95'] else 'Baseline'
        ]
    }
    
    df = pd.DataFrame(data)
    
    # CSV 저장
    df.to_csv(OUTPUT_DIR / '5_key_findings.csv', index=False)
    print(f"   Saved: {OUTPUT_DIR / '5_key_findings.csv'}")
    
    # Markdown 저장
    with open(OUTPUT_DIR / '5_key_findings.md', 'w', encoding='utf-8') as f:
        f.write("# Key Findings Summary\n\n")
        f.write("| Finding | Baseline | MGD | Advantage |\n")
        f.write("|---------|----------|-----|-----------|\n")
        for _, row in df.iterrows():
            f.write(f"| {row['Finding']} | {row['Baseline']} | {row['MGD']} | {row['Advantage']} |\n")
        f.write("\n\n## Interpretation\n\n")
        f.write("- **Baseline**: Optimal at Conf=0.3, balanced detection\n")
        f.write("- **MGD**: Optimal at Conf=0.4, high-confidence precision\n")
        f.write("- **MGD Strength**: Higher precision at Conf=0.4 (0.767 vs 0.757)\n")
        f.write("- **Baseline Strength**: Higher recall at lower thresholds\n")
    print(f"   Saved: {OUTPUT_DIR / '5_key_findings.md'}")
    
    # LaTeX 저장
    with open(OUTPUT_DIR / '5_key_findings.tex', 'w', encoding='utf-8') as f:
        f.write("% Key Findings Summary\n")
        f.write("\\begin{table}[htbp]\n")
        f.write("\\centering\n")
        f.write("\\caption{Key Findings Summary}\n")
        f.write("\\label{tab:key_findings}\n")
        f.write("\\begin{tabular}{l|l|l|c}\n")
        f.write("\\hline\n")
        f.write("\\textbf{Finding} & \\textbf{Baseline} & \\textbf{MGD} & \\textbf{Advantage} \\\\\n")
        f.write("\\hline\n")
        
        for _, row in df.iterrows():
            baseline_val = row['Baseline'].replace('_', '\\_')
            mgd_val = row['MGD'].replace('_', '\\_')
            f.write(f"{row['Finding']} & {baseline_val} & {mgd_val} & {row['Advantage']} \\\\\n")
        
        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")
    print(f"   Saved: {OUTPUT_DIR / '5_key_findings.tex'}")


def main():
    """메인 실행 함수"""
    print("\nLoading data...")
    mgd_threshold, baseline_threshold, mgd_training, baseline_training = load_data()
    
    print("\nGenerating tables...")
    create_main_results_table(mgd_threshold, baseline_threshold, mgd_training, baseline_training)
    create_threshold_tuning_table(mgd_threshold, baseline_threshold)
    create_training_summary_table(mgd_training, baseline_training)
    create_sweet_spot_table(mgd_threshold, baseline_threshold)
    create_key_findings_table(mgd_threshold, baseline_threshold)
    
    print("\n" + "=" * 80)
    print("✅ All tables created successfully!")
    print(f"📁 Output directory: {OUTPUT_DIR.absolute()}")
    print("=" * 80)
    print("\nGenerated files (CSV, Markdown, LaTeX):")
    print("  1. Main Results Comparison")
    print("  2. Threshold Tuning Detail")
    print("  3. Training Summary")
    print("  4. Sweet Spot Comparison")
    print("  5. Key Findings Summary")
    print("\n")


if __name__ == "__main__":
    main()
