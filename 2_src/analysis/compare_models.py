"""
두 모델의 검증 데이터셋 예측 결과를 시각적으로 비교하는 스크립트

Baseline vs MGD 모델의 탐지 결과를 나란히 비교합니다.
"""

import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import random

def compare_models_on_validation(
    baseline_model_path: str,
    mgd_model_path: str,
    data_yaml: str,
    output_dir: str = "5_comparison",
    num_samples: int = 20,
    conf_threshold: float = 0.25
):
    """
    두 모델의 검증 데이터셋 예측 결과를 비교
    
    Args:
        baseline_model_path: Baseline 모델 경로
        mgd_model_path: MGD 모델 경로
        data_yaml: 데이터셋 YAML 경로
        output_dir: 비교 결과 저장 디렉토리
        num_samples: 비교할 샘플 수
        conf_threshold: Confidence threshold
    """
    
    print("=" * 80)
    print("🔍 모델 비교 시작")
    print("=" * 80)
    
    # 출력 디렉토리 생성
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)
    
    # 모델 로드
    print("\n📦 모델 로드 중...")
    baseline_model = YOLO(baseline_model_path)
    mgd_model = YOLO(mgd_model_path)
    print(f"✅ Baseline: {baseline_model_path}")
    print(f"✅ MGD: {mgd_model_path}")
    
    # 검증 데이터셋 경로 가져오기
    import yaml
    with open(data_yaml, 'r') as f:
        data_config = yaml.safe_load(f)
    
    # 절대 경로 직접 사용
    val_images_path = Path(data_config['val'])
    val_images = list(val_images_path.glob('*.jpg'))
    
    print(f"\n📊 검증 이미지 수: {len(val_images)}")
    
    # 랜덤 샘플 선택
    random.seed(42)
    sample_images = random.sample(val_images, min(num_samples, len(val_images)))
    
    print(f"🎯 비교할 샘플 수: {len(sample_images)}")
    print("\n" + "=" * 80)
    
    # 각 이미지에 대해 비교
    for idx, img_path in enumerate(sample_images, 1):
        print(f"\n[{idx}/{len(sample_images)}] {img_path.name}")
        
        # 원본 이미지 로드
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        
        # Baseline 예측
        baseline_results = baseline_model.predict(
            img_path, 
            conf=conf_threshold, 
            verbose=False
        )[0]
        
        # MGD 예측
        mgd_results = mgd_model.predict(
            img_path, 
            conf=conf_threshold, 
            verbose=False
        )[0]
        
        # 결과 시각화
        baseline_img = baseline_results.plot()
        mgd_img = mgd_results.plot()
        
        # 나란히 배치
        comparison = np.hstack([baseline_img, mgd_img])
        
        # 텍스트 추가
        comparison = add_labels(comparison, baseline_results, mgd_results)
        
        # 저장
        output_file = output_path / f"compare_{idx:03d}_{img_path.stem}.jpg"
        cv2.imwrite(str(output_file), comparison)
        
        # 통계 출력
        baseline_count = len(baseline_results.boxes)
        mgd_count = len(mgd_results.boxes)
        print(f"  Baseline: {baseline_count} objects")
        print(f"  MGD: {mgd_count} objects")
        if mgd_count > baseline_count:
            print(f"  ✅ MGD가 {mgd_count - baseline_count}개 더 탐지")
        elif baseline_count > mgd_count:
            print(f"  ⚠️  Baseline이 {baseline_count - mgd_count}개 더 탐지")
    
    print("\n" + "=" * 80)
    print(f"✅ 비교 완료! 결과 저장: {output_path}")
    print("=" * 80)


def add_labels(img, baseline_results, mgd_results):
    """비교 이미지에 레이블 추가"""
    h, w = img.shape[:2]
    
    # 상단에 레이블 공간 추가
    label_height = 60
    labeled_img = np.ones((h + label_height, w, 3), dtype=np.uint8) * 255
    labeled_img[label_height:, :] = img
    
    # Baseline 레이블
    cv2.putText(
        labeled_img, 
        f"Baseline ({len(baseline_results.boxes)} objects)", 
        (20, 40), 
        cv2.FONT_HERSHEY_SIMPLEX, 
        1.2, 
        (0, 0, 255), 
        2
    )
    
    # MGD 레이블
    cv2.putText(
        labeled_img, 
        f"MGD ({len(mgd_results.boxes)} objects)", 
        (w // 2 + 20, 40), 
        cv2.FONT_HERSHEY_SIMPLEX, 
        1.2, 
        (0, 128, 255), 
        2
    )
    
    # 구분선
    cv2.line(labeled_img, (w // 2, label_height), (w // 2, h + label_height), (128, 128, 128), 3)
    
    return labeled_img


if __name__ == "__main__":
    # 경로 설정
    baseline_model = "4_runs/detect/yolo11s_baseline_50/weights/best.pt"
    mgd_model = "4_runs/detect/yolo11s_mgd_lambda5_mask40_optimized/weights/best.pt"
    data_yaml = "1_data/Fruits-detection/data.yaml"
    
    # 비교 실행
    compare_models_on_validation(
        baseline_model_path=baseline_model,
        mgd_model_path=mgd_model,
        data_yaml=data_yaml,
        output_dir="5_comparison",
        num_samples=200,  # 200개 샘플 비교
        conf_threshold=0.25
    )
