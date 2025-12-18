"""
MGD vs Baseline 시각화 자료 생성

논문 및 발표용 그래프 생성:
1. Threshold별 성능 비교 (Precision, Recall, mAP)
2. 학습 곡선 비교 (Training curves)
3. Sweet Spot 분석
4. Confidence 분포 비교
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

# 한글 폰트 설정
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# 스타일 설정
sns.set_style("whitegrid")
sns.set_palette("husl")

# 출력 디렉토리
OUTPUT_DIR = Path("5_comparison/visualizations")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("MGD vs Baseline Visualization Generator")
print("=" * 80)


def load_data():
    """데이터 로드"""
    # Threshold tuning 결과
    mgd_threshold = pd.read_csv("mgd_threshold_tuning.csv")
    baseline_threshold = pd.read_csv("baseline_threshold_tuning.csv")
    
    # 학습 결과 - 컬럼명 공백 제거
    mgd_training = pd.read_csv("4_runs/detect/yolo11s_mgd_lambda5_mask40_optimized/mask_results.csv")
    mgd_training.columns = mgd_training.columns.str.strip()
    
    baseline_training = pd.read_csv("4_runs/detect/yolo11s_baseline_50/base_results.csv")
    baseline_training.columns = baseline_training.columns.str.strip()
    
    return mgd_threshold, baseline_threshold, mgd_training, baseline_training


def plot_threshold_comparison(mgd_df, baseline_df):
    """Threshold별 성능 비교 그래프"""
    print("\n[1/6] Creating threshold comparison plots...")
    
    # IoU 0.5로 필터링
    mgd_iou5 = mgd_df[mgd_df['iou_threshold'] == 0.5].sort_values('conf_threshold')
    baseline_iou5 = baseline_df[baseline_df['iou_threshold'] == 0.5].sort_values('conf_threshold')
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('MGD vs Baseline: Performance by Confidence Threshold (IoU=0.5)', 
                 fontsize=16, fontweight='bold')
    
    metrics = [
        ('precision', 'Precision', axes[0, 0]),
        ('recall', 'Recall', axes[0, 1]),
        ('mAP50', 'mAP@0.5', axes[1, 0]),
        ('mAP50-95', 'mAP@0.5:0.95', axes[1, 1])
    ]
    
    for metric, title, ax in metrics:
        ax.plot(baseline_iou5['conf_threshold'], baseline_iou5[metric], 
                marker='o', linewidth=2, markersize=8, label='Baseline', color='#2E86AB')
        ax.plot(mgd_iou5['conf_threshold'], mgd_iou5[metric], 
                marker='s', linewidth=2, markersize=8, label='MGD', color='#A23B72')
        
        # Sweet spot 표시
        baseline_max_idx = baseline_iou5[metric].idxmax()
        mgd_max_idx = mgd_iou5[metric].idxmax()
        
        ax.scatter(baseline_iou5.loc[baseline_max_idx, 'conf_threshold'],
                  baseline_iou5.loc[baseline_max_idx, metric],
                  s=200, marker='*', color='gold', edgecolors='black', 
                  linewidths=2, zorder=5, label='Best')
        ax.scatter(mgd_iou5.loc[mgd_max_idx, 'conf_threshold'],
                  mgd_iou5.loc[mgd_max_idx, metric],
                  s=200, marker='*', color='gold', edgecolors='black', 
                  linewidths=2, zorder=5)
        
        ax.set_xlabel('Confidence Threshold', fontsize=11, fontweight='bold')
        ax.set_ylabel(title, fontsize=11, fontweight='bold')
        ax.set_title(f'{title} Comparison', fontsize=12, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0.2, 0.5)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '1_threshold_comparison.png', dpi=300, bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / '1_threshold_comparison.pdf', bbox_inches='tight')
    print(f"   Saved: {OUTPUT_DIR / '1_threshold_comparison.png'}")
    plt.close()


def plot_precision_recall_tradeoff(mgd_df, baseline_df):
    """Precision-Recall Trade-off"""
    print("\n[2/6] Creating Precision-Recall trade-off plot...")
    
    mgd_iou5 = mgd_df[mgd_df['iou_threshold'] == 0.5].sort_values('conf_threshold')
    baseline_iou5 = baseline_df[baseline_df['iou_threshold'] == 0.5].sort_values('conf_threshold')
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Baseline
    ax.plot(baseline_iou5['recall'], baseline_iou5['precision'], 
            marker='o', linewidth=2.5, markersize=10, label='Baseline', 
            color='#2E86AB', alpha=0.8)
    
    # MGD
    ax.plot(mgd_iou5['recall'], mgd_iou5['precision'], 
            marker='s', linewidth=2.5, markersize=10, label='MGD', 
            color='#A23B72', alpha=0.8)
    
    # Confidence threshold 라벨 추가
    for idx, row in baseline_iou5.iterrows():
        if row['conf_threshold'] in [0.25, 0.3, 0.35, 0.4, 0.45]:
            ax.annotate(f"{row['conf_threshold']:.2f}", 
                       (row['recall'], row['precision']),
                       textcoords="offset points", xytext=(5, 5), 
                       fontsize=9, alpha=0.7, color='#2E86AB')
    
    for idx, row in mgd_iou5.iterrows():
        if row['conf_threshold'] in [0.25, 0.3, 0.35, 0.4, 0.45]:
            ax.annotate(f"{row['conf_threshold']:.2f}", 
                       (row['recall'], row['precision']),
                       textcoords="offset points", xytext=(5, -15), 
                       fontsize=9, alpha=0.7, color='#A23B72')
    
    ax.set_xlabel('Recall', fontsize=13, fontweight='bold')
    ax.set_ylabel('Precision', fontsize=13, fontweight='bold')
    ax.set_title('Precision-Recall Trade-off (IoU=0.5)', 
                fontsize=15, fontweight='bold')
    ax.legend(loc='best', fontsize=12)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '2_precision_recall_tradeoff.png', dpi=300, bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / '2_precision_recall_tradeoff.pdf', bbox_inches='tight')
    print(f"   Saved: {OUTPUT_DIR / '2_precision_recall_tradeoff.png'}")
    plt.close()


def plot_training_curves(mgd_train, baseline_train):
    """학습 곡선 비교"""
    print("\n[3/6] Creating training curves...")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('MGD vs Baseline: Training Curves (50 Epochs)', 
                 fontsize=16, fontweight='bold')
    
    metrics = [
        ('metrics/precision(B)', 'Precision', axes[0, 0]),
        ('metrics/recall(B)', 'Recall', axes[0, 1]),
        ('metrics/mAP50(B)', 'mAP@0.5', axes[1, 0]),
        ('metrics/mAP50-95(B)', 'mAP@0.5:0.95', axes[1, 1])
    ]
    
    for metric, title, ax in metrics:
        ax.plot(baseline_train['epoch'], baseline_train[metric], 
                linewidth=2, label='Baseline', color='#2E86AB', alpha=0.8)
        ax.plot(mgd_train['epoch'], mgd_train[metric], 
                linewidth=2, label='MGD', color='#A23B72', alpha=0.8)
        
        # 최종 값 표시
        baseline_final = baseline_train[metric].iloc[-1]
        mgd_final = mgd_train[metric].iloc[-1]
        
        ax.axhline(y=baseline_final, color='#2E86AB', linestyle='--', 
                  alpha=0.3, linewidth=1)
        ax.axhline(y=mgd_final, color='#A23B72', linestyle='--', 
                  alpha=0.3, linewidth=1)
        
        ax.text(52, baseline_final, f'{baseline_final:.3f}', 
               fontsize=9, color='#2E86AB', fontweight='bold')
        ax.text(52, mgd_final, f'{mgd_final:.3f}', 
               fontsize=9, color='#A23B72', fontweight='bold')
        
        ax.set_xlabel('Epoch', fontsize=11, fontweight='bold')
        ax.set_ylabel(title, fontsize=11, fontweight='bold')
        ax.set_title(f'{title} over Training', fontsize=12, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 52)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '3_training_curves.png', dpi=300, bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / '3_training_curves.pdf', bbox_inches='tight')
    print(f"   Saved: {OUTPUT_DIR / '3_training_curves.png'}")
    plt.close()


def plot_loss_curves(mgd_train, baseline_train):
    """Loss 곡선 비교"""
    print("\n[4/6] Creating loss curves...")
    
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('MGD vs Baseline: Loss Curves', fontsize=16, fontweight='bold')
    
    losses = [
        ('val/box_loss', 'Box Loss', axes[0]),
        ('val/cls_loss', 'Classification Loss', axes[1]),
        ('val/dfl_loss', 'DFL Loss', axes[2])
    ]
    
    for loss, title, ax in losses:
        ax.plot(baseline_train['epoch'], baseline_train[loss], 
                linewidth=2, label='Baseline', color='#2E86AB', alpha=0.8)
        ax.plot(mgd_train['epoch'], mgd_train[loss], 
                linewidth=2, label='MGD', color='#A23B72', alpha=0.8)
        
        ax.set_xlabel('Epoch', fontsize=11, fontweight='bold')
        ax.set_ylabel('Loss', fontsize=11, fontweight='bold')
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 52)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '4_loss_curves.png', dpi=300, bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / '4_loss_curves.pdf', bbox_inches='tight')
    print(f"   Saved: {OUTPUT_DIR / '4_loss_curves.png'}")
    plt.close()


def plot_sweet_spot_analysis(mgd_df, baseline_df):
    """Sweet Spot 분석"""
    print("\n[5/6] Creating sweet spot analysis...")
    
    mgd_iou5 = mgd_df[mgd_df['iou_threshold'] == 0.5].sort_values('conf_threshold')
    baseline_iou5 = baseline_df[baseline_df['iou_threshold'] == 0.5].sort_values('conf_threshold')
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # mAP50 플롯
    ax.plot(baseline_iou5['conf_threshold'], baseline_iou5['mAP50'], 
            marker='o', linewidth=3, markersize=10, label='Baseline mAP@0.5', 
            color='#2E86AB', alpha=0.8)
    ax.plot(mgd_iou5['conf_threshold'], mgd_iou5['mAP50'], 
            marker='s', linewidth=3, markersize=10, label='MGD mAP@0.5', 
            color='#A23B72', alpha=0.8)
    
    # Sweet spot 강조
    baseline_best = baseline_iou5.loc[baseline_iou5['mAP50'].idxmax()]
    mgd_best = mgd_iou5.loc[mgd_iou5['mAP50'].idxmax()]
    
    # Baseline sweet spot
    ax.axvline(x=baseline_best['conf_threshold'], color='#2E86AB', 
              linestyle='--', alpha=0.5, linewidth=2)
    ax.scatter(baseline_best['conf_threshold'], baseline_best['mAP50'],
              s=300, marker='*', color='gold', edgecolors='#2E86AB', 
              linewidths=3, zorder=5)
    ax.annotate(f"Baseline Sweet Spot\nConf={baseline_best['conf_threshold']:.2f}\nmAP50={baseline_best['mAP50']:.3f}",
               xy=(baseline_best['conf_threshold'], baseline_best['mAP50']),
               xytext=(baseline_best['conf_threshold']-0.05, baseline_best['mAP50']+0.01),
               fontsize=10, fontweight='bold', color='#2E86AB',
               bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='#2E86AB', alpha=0.8))
    
    # MGD sweet spot
    ax.axvline(x=mgd_best['conf_threshold'], color='#A23B72', 
              linestyle='--', alpha=0.5, linewidth=2)
    ax.scatter(mgd_best['conf_threshold'], mgd_best['mAP50'],
              s=300, marker='*', color='gold', edgecolors='#A23B72', 
              linewidths=3, zorder=5)
    ax.annotate(f"MGD Sweet Spot\nConf={mgd_best['conf_threshold']:.2f}\nmAP50={mgd_best['mAP50']:.3f}",
               xy=(mgd_best['conf_threshold'], mgd_best['mAP50']),
               xytext=(mgd_best['conf_threshold']+0.01, mgd_best['mAP50']-0.015),
               fontsize=10, fontweight='bold', color='#A23B72',
               bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='#A23B72', alpha=0.8))
    
    ax.set_xlabel('Confidence Threshold', fontsize=13, fontweight='bold')
    ax.set_ylabel('mAP@0.5', fontsize=13, fontweight='bold')
    ax.set_title('Sweet Spot Analysis: Optimal Confidence Threshold', 
                fontsize=15, fontweight='bold')
    ax.legend(loc='lower left', fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0.2, 0.5)
    ax.set_ylim(0.58, 0.61)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '5_sweet_spot_analysis.png', dpi=300, bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / '5_sweet_spot_analysis.pdf', bbox_inches='tight')
    print(f"   Saved: {OUTPUT_DIR / '5_sweet_spot_analysis.png'}")
    plt.close()


def plot_final_comparison_table(mgd_df, baseline_df, mgd_train, baseline_train):
    """최종 비교 테이블"""
    print("\n[6/6] Creating final comparison table...")
    
    # 최적 설정 찾기
    mgd_iou5 = mgd_df[mgd_df['iou_threshold'] == 0.5]
    baseline_iou5 = baseline_df[baseline_df['iou_threshold'] == 0.5]
    
    mgd_best = mgd_iou5.loc[mgd_iou5['mAP50-95'].idxmax()]
    baseline_best = baseline_iou5.loc[baseline_iou5['mAP50-95'].idxmax()]
    
    # 학습 최종 결과
    mgd_train_final = mgd_train.iloc[-1]
    baseline_train_final = baseline_train.iloc[-1]
    
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis('tight')
    ax.axis('off')
    
    # 테이블 데이터
    table_data = [
        ['Metric', 'Baseline\n(Training)', 'MGD\n(Training)', 'Δ', 
         'Baseline\n(Tuned)', 'MGD\n(Tuned)', 'Δ'],
        ['', '', '', '', '', '', ''],
        ['Precision', f"{baseline_train_final['metrics/precision(B)']:.3f}", 
         f"{mgd_train_final['metrics/precision(B)']:.3f}",
         f"{(mgd_train_final['metrics/precision(B)'] - baseline_train_final['metrics/precision(B)'])*100:+.1f}%",
         f"{baseline_best['precision']:.3f}",
         f"{mgd_best['precision']:.3f}",
         f"{(mgd_best['precision'] - baseline_best['precision'])*100:+.1f}%"],
        
        ['Recall', f"{baseline_train_final['metrics/recall(B)']:.3f}", 
         f"{mgd_train_final['metrics/recall(B)']:.3f}",
         f"{(mgd_train_final['metrics/recall(B)'] - baseline_train_final['metrics/recall(B)'])*100:+.1f}%",
         f"{baseline_best['recall']:.3f}",
         f"{mgd_best['recall']:.3f}",
         f"{(mgd_best['recall'] - baseline_best['recall'])*100:+.1f}%"],
        
        ['mAP@0.5', f"{baseline_train_final['metrics/mAP50(B)']:.3f}", 
         f"{mgd_train_final['metrics/mAP50(B)']:.3f}",
         f"{(mgd_train_final['metrics/mAP50(B)'] - baseline_train_final['metrics/mAP50(B)'])*100:+.1f}%",
         f"{baseline_best['mAP50']:.3f}",
         f"{mgd_best['mAP50']:.3f}",
         f"{(mgd_best['mAP50'] - baseline_best['mAP50'])*100:+.1f}%"],
        
        ['mAP@0.5:0.95', f"{baseline_train_final['metrics/mAP50-95(B)']:.3f}", 
         f"{mgd_train_final['metrics/mAP50-95(B)']:.3f}",
         f"{(mgd_train_final['metrics/mAP50-95(B)'] - baseline_train_final['metrics/mAP50-95(B)'])*100:+.1f}%",
         f"{baseline_best['mAP50-95']:.3f}",
         f"{mgd_best['mAP50-95']:.3f}",
         f"{(mgd_best['mAP50-95'] - baseline_best['mAP50-95'])*100:+.1f}%"],
        
        ['', '', '', '', '', '', ''],
        ['Optimal Conf', '-', '-', '-',
         f"{baseline_best['conf_threshold']:.2f}",
         f"{mgd_best['conf_threshold']:.2f}", '-'],
    ]
    
    table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                    colWidths=[0.15, 0.12, 0.12, 0.08, 0.12, 0.12, 0.08])
    
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.5)
    
    # 헤더 스타일
    for i in range(7):
        table[(0, i)].set_facecolor('#4A90E2')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # 행 색상
    for i in range(2, 6):
        for j in range(7):
            if j == 0:
                table[(i, j)].set_facecolor('#E8F4F8')
                table[(i, j)].set_text_props(weight='bold')
            elif j in [1, 2, 4, 5]:
                table[(i, j)].set_facecolor('#F5F5F5')
            else:  # Delta columns
                table[(i, j)].set_facecolor('#FFF9E6')
    
    # 마지막 행 (Optimal Conf)
    for j in range(7):
        table[(7, j)].set_facecolor('#E8F4F8')
        if j == 0:
            table[(7, j)].set_text_props(weight='bold')
    
    plt.title('MGD vs Baseline: Final Performance Comparison', 
             fontsize=16, fontweight='bold', pad=20)
    
    plt.savefig(OUTPUT_DIR / '6_final_comparison_table.png', dpi=300, bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / '6_final_comparison_table.pdf', bbox_inches='tight')
    print(f"   Saved: {OUTPUT_DIR / '6_final_comparison_table.png'}")
    plt.close()


def main():
    """메인 실행 함수"""
    print("\nLoading data...")
    mgd_threshold, baseline_threshold, mgd_training, baseline_training = load_data()
    
    print("\nGenerating visualizations...")
    plot_threshold_comparison(mgd_threshold, baseline_threshold)
    plot_precision_recall_tradeoff(mgd_threshold, baseline_threshold)
    plot_training_curves(mgd_training, baseline_training)
    plot_loss_curves(mgd_training, baseline_training)
    plot_sweet_spot_analysis(mgd_threshold, baseline_threshold)
    plot_final_comparison_table(mgd_threshold, baseline_threshold, 
                                mgd_training, baseline_training)
    
    print("\n" + "=" * 80)
    print("✅ All visualizations created successfully!")
    print(f"📁 Output directory: {OUTPUT_DIR.absolute()}")
    print("=" * 80)
    print("\nGenerated files:")
    print("  1. 1_threshold_comparison.png/pdf")
    print("  2. 2_precision_recall_tradeoff.png/pdf")
    print("  3. 3_training_curves.png/pdf")
    print("  4. 4_loss_curves.png/pdf")
    print("  5. 5_sweet_spot_analysis.png/pdf")
    print("  6. 6_final_comparison_table.png/pdf")
    print("\n")


if __name__ == "__main__":
    main()
