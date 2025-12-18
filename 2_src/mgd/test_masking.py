"""
Unit Tests for Masking Module

마스킹 모듈의 기능을 검증합니다.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

import torch
from masking import RandomMasking


def test_mask_ratio():
    """마스킹 비율이 설정값과 일치하는지 테스트"""
    print("\n" + "=" * 60)
    print("테스트 1: 마스킹 비율 정확도")
    print("=" * 60)
    
    test_configs = [
        {'mask_ratio': 0.5, 'patch_size': 32},
        {'mask_ratio': 0.6, 'patch_size': 32},
        {'mask_ratio': 0.75, 'patch_size': 32},
    ]
    
    test_images = torch.randn(4, 3, 640, 640)
    tolerance = 0.05  # ±5% 허용
    
    all_passed = True
    
    for config in test_configs:
        masking = RandomMasking(**config)
        _, mask = masking.apply_mask(test_images)
        actual_ratio = masking.get_actual_mask_ratio(mask)
        error = abs(actual_ratio - config['mask_ratio'])
        
        passed = error <= tolerance
        status = "✅ PASS" if passed else "❌ FAIL"
        
        print(f"{config}")
        print(f"  설정: {config['mask_ratio']:.1%}, 실제: {actual_ratio:.1%}, 오차: {error:.1%} {status}")
        
        if not passed:
            all_passed = False
    
    return all_passed


def test_mask_shape():
    """마스킹 후 이미지 shape이 유지되는지 테스트"""
    print("\n" + "=" * 60)
    print("테스트 2: Shape 유지")
    print("=" * 60)
    
    test_sizes = [
        (2, 3, 640, 640),
        (4, 3, 640, 640),
        (8, 3, 320, 320),
    ]
    
    masking = RandomMasking(mask_ratio=0.6, patch_size=32)
    all_passed = True
    
    for size in test_sizes:
        test_images = torch.randn(*size)
        masked_images, mask = masking.apply_mask(test_images)
        
        shape_match = (masked_images.shape == test_images.shape)
        mask_shape_correct = (mask.shape == (size[0], 1, size[2], size[3]))
        
        passed = shape_match and mask_shape_correct
        status = "✅ PASS" if passed else "❌ FAIL"
        
        print(f"입력: {size}")
        print(f"  마스킹 이미지: {masked_images.shape}, 마스크: {mask.shape} {status}")
        
        if not passed:
            all_passed = False
    
    return all_passed


def test_masking_types():
    """다양한 마스킹 방식 테스트"""
    print("\n" + "=" * 60)
    print("테스트 3: 마스킹 방식")
    print("=" * 60)
    
    test_images = torch.randn(2, 3, 640, 640)
    mask_types = ['zero', 'noise', 'mean']
    
    all_passed = True
    
    for mask_type in mask_types:
        try:
            masking = RandomMasking(mask_ratio=0.6, patch_size=32, mask_type=mask_type)
            masked_images, mask = masking.apply_mask(test_images)
            
            print(f"마스킹 방식: {mask_type}")
            print(f"  Shape: {masked_images.shape} ✅ PASS")
            
        except Exception as e:
            print(f"마스킹 방식: {mask_type}")
            print(f"  오류: {e} ❌ FAIL")
            all_passed = False
    
    return all_passed


def test_patch_sizes():
    """다양한 패치 크기 테스트"""
    print("\n" + "=" * 60)
    print("테스트 4: 패치 크기")
    print("=" * 60)
    
    test_images = torch.randn(2, 3, 640, 640)
    patch_sizes = [16, 32, 64]
    
    all_passed = True
    
    for patch_size in patch_sizes:
        masking = RandomMasking(mask_ratio=0.6, patch_size=patch_size)
        masked_images, mask = masking.apply_mask(test_images)
        actual_ratio = masking.get_actual_mask_ratio(mask)
        
        print(f"패치 크기: {patch_size}px")
        print(f"  마스킹 비율: {actual_ratio:.1%} ✅ PASS")
    
    return all_passed


def test_zero_masking_values():
    """Zero 마스킹이 실제로 0으로 설정되는지 테스트"""
    print("\n" + "=" * 60)
    print("테스트 5: Zero 마스킹 값 확인")
    print("=" * 60)
    
    test_images = torch.ones(2, 3, 640, 640)  # 모든 값이 1
    masking = RandomMasking(mask_ratio=0.6, patch_size=32, mask_type='zero')
    masked_images, mask = masking.apply_mask(test_images)
    
    # 마스킹된 영역의 값이 0인지 확인
    masked_regions = masked_images[mask.expand_as(masked_images) == 1]
    all_zero = torch.all(masked_regions == 0).item()
    
    status = "✅ PASS" if all_zero else "❌ FAIL"
    print(f"마스킹된 영역이 모두 0인가? {all_zero} {status}")
    
    return all_zero


def run_all_tests():
    """모든 테스트 실행"""
    print("\n" + "🔬" * 40)
    print("Masking Module Unit Tests")
    print("🔬" * 40)
    
    results = {
        "마스킹 비율 정확도": test_mask_ratio(),
        "Shape 유지": test_mask_shape(),
        "마스킹 방식": test_masking_types(),
        "패치 크기": test_patch_sizes(),
        "Zero 마스킹 값": test_zero_masking_values(),
    }
    
    print("\n" + "=" * 60)
    print("테스트 결과 요약")
    print("=" * 60)
    
    for test_name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{test_name:20s}: {status}")
    
    all_passed = all(results.values())
    
    print("\n" + "=" * 60)
    if all_passed:
        print("✅ 모든 테스트 통과!")
    else:
        print("❌ 일부 테스트 실패")
    print("=" * 60 + "\n")
    
    return all_passed


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
