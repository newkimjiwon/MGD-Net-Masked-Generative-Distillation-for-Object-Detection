"""
Confidence Threshold와 NMS 파라미터를 조정하여 MGD 모델의 Precision을 개선하는 스크립트

재학습 없이 즉시 테스트 가능
"""

from ultralytics import YOLO
from pathlib import Path
import pandas as pd

def test_threshold_combinations(
    model_path: str,
    data_yaml: str,
    output_csv: str = "threshold_tuning_results.csv"
):
    """
    다양한 Confidence Threshold와 NMS IOU를 테스트
    
    Args:
        model_path: 모델 경로
        data_yaml: 데이터셋 YAML
        output_csv: 결과 저장 CSV
    """
    
    print("=" * 80)
    print("🎯 Threshold Tuning 시작")
    print("=" * 80)
    
    # 모델 로드
    model = YOLO(model_path)
    
    # 테스트할 조합
    conf_thresholds = [0.25, 0.30, 0.35, 0.40, 0.45]
    iou_thresholds = [0.5, 0.6, 0.7]
    
    results = []
    
    total_tests = len(conf_thresholds) * len(iou_thresholds)
    current_test = 0
    
    for conf in conf_thresholds:
        for iou in iou_thresholds:
            current_test += 1
            print(f"\n[{current_test}/{total_tests}] Testing conf={conf}, iou={iou}")
            
            # Validation 실행
            metrics = model.val(
                data=data_yaml,
                conf=conf,
                iou=iou,
                verbose=False
            )
            
            # 결과 저장
            result = {
                'conf_threshold': conf,
                'iou_threshold': iou,
                'precision': metrics.box.p.mean(),
                'recall': metrics.box.r.mean(),
                'mAP50': metrics.box.map50,
                'mAP50-95': metrics.box.map,
            }
            results.append(result)
            
            print(f"  Precision: {result['precision']:.3f}")
            print(f"  Recall: {result['recall']:.3f}")
            print(f"  mAP50: {result['mAP50']:.3f}")
            print(f"  mAP50-95: {result['mAP50-95']:.3f}")
    
    # DataFrame 생성
    df = pd.DataFrame(results)
    
    # 정렬 (mAP50-95 기준)
    df = df.sort_values('mAP50-95', ascending=False)
    
    # CSV 저장
    df.to_csv(output_csv, index=False)
    
    print("\n" + "=" * 80)
    print("✅ Tuning 완료!")
    print(f"📁 결과 저장: {output_csv}")
    print("\n🏆 Top 5 조합:")
    print(df.head(5).to_string(index=False))
    print("=" * 80)
    
    return df


if __name__ == "__main__":
    # MGD 모델 테스트
    print("\n🔍 MGD 모델 Threshold Tuning")
    mgd_results = test_threshold_combinations(
        model_path="4_runs/detect/yolo11s_mgd_lambda5_mask40_optimized/weights/best.pt",
        data_yaml="1_data/Fruits-detection/data.yaml",
        output_csv="mgd_threshold_tuning.csv"
    )
    
    # Baseline 모델 테스트 (비교용)
    print("\n\n🔍 Baseline 모델 Threshold Tuning")
    baseline_results = test_threshold_combinations(
        model_path="4_runs/detect/yolo11s_baseline_50/weights/best.pt",
        data_yaml="1_data/Fruits-detection/data.yaml",
        output_csv="baseline_threshold_tuning.csv"
    )
