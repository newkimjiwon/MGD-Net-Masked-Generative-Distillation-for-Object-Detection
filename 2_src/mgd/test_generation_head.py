"""
Unit Tests for Generation Head

Generation Head의 기능을 검증합니다.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

import torch
from generation_head import GenerationHead, LightweightGenerationHead


def test_output_shape():
    """출력 shape 테스트"""
    print("\n" + "=" * 60)
    print("테스트 1: 출력 Shape")
    print("=" * 60)
    
    gen_head = GenerationHead(in_channels=512, out_channels=384)
    
    test_cases = [
        (2, 512, 10, 10),
        (4, 512, 20, 20),
        (8, 512, 40, 40),
    ]
    
    all_passed = True
    
    for input_shape in test_cases:
        test_input = torch.randn(*input_shape)
        output = gen_head(test_input)
        
        expected_shape = (input_shape[0], 384, input_shape[2], input_shape[3])
        passed = (output.shape == expected_shape)
        status = "✅ PASS" if passed else "❌ FAIL"
        
        print(f"입력: {input_shape} → 출력: {output.shape} (예상: {expected_shape}) {status}")
        
        if not passed:
            all_passed = False
    
    return all_passed


def test_gradient_flow():
    """Gradient 흐름 테스트"""
    print("\n" + "=" * 60)
    print("테스트 2: Gradient 흐름")
    print("=" * 60)
    
    gen_head = GenerationHead(in_channels=512, out_channels=384)
    test_input = torch.randn(2, 512, 20, 20, requires_grad=True)
    
    # Forward
    output = gen_head(test_input)
    loss = output.mean()
    
    # Backward
    loss.backward()
    
    has_grad = test_input.grad is not None
    status = "✅ PASS" if has_grad else "❌ FAIL"
    
    print(f"입력 gradient 존재: {has_grad} {status}")
    
    if has_grad:
        print(f"Gradient shape: {test_input.grad.shape}")
        print(f"Gradient mean: {test_input.grad.mean():.6f}")
    
    return has_grad


def test_parameter_count():
    """파라미터 수 테스트"""
    print("\n" + "=" * 60)
    print("테스트 3: 파라미터 수")
    print("=" * 60)
    
    gen_head = GenerationHead(in_channels=512, out_channels=384)
    lightweight_gen_head = LightweightGenerationHead(in_channels=512, out_channels=384)
    
    num_params = gen_head.get_num_params()
    num_params_lightweight = lightweight_gen_head.get_num_params()
    
    # 예상 파라미터 수 (대략적)
    # Conv3x3: 512 * 512 * 3 * 3 = 2,359,296
    # BatchNorm: 512 * 2 = 1,024
    # Conv1x1: 512 * 384 * 1 * 1 = 196,608
    # Total ≈ 2.5M
    
    expected_range = (2_000_000, 3_000_000)
    passed = expected_range[0] <= num_params <= expected_range[1]
    status = "✅ PASS" if passed else "❌ FAIL"
    
    print(f"GenerationHead 파라미터: {num_params:,} {status}")
    print(f"LightweightGenerationHead 파라미터: {num_params_lightweight:,}")
    print(f"경량화 비율: {num_params_lightweight / num_params:.1%}")
    
    return passed


def test_batchnorm_option():
    """BatchNorm 옵션 테스트"""
    print("\n" + "=" * 60)
    print("테스트 4: BatchNorm 옵션")
    print("=" * 60)
    
    gen_head_with_bn = GenerationHead(in_channels=512, out_channels=384, use_batchnorm=True)
    gen_head_without_bn = GenerationHead(in_channels=512, out_channels=384, use_batchnorm=False)
    
    test_input = torch.randn(2, 512, 20, 20)
    
    output_with_bn = gen_head_with_bn(test_input)
    output_without_bn = gen_head_without_bn(test_input)
    
    print(f"BatchNorm 사용: {output_with_bn.shape} ✅ PASS")
    print(f"BatchNorm 미사용: {output_without_bn.shape} ✅ PASS")
    
    return True


def test_different_channel_configs():
    """다양한 채널 설정 테스트"""
    print("\n" + "=" * 60)
    print("테스트 5: 다양한 채널 설정")
    print("=" * 60)
    
    configs = [
        (256, 192),  # 작은 모델
        (512, 384),  # YOLO11-s → DINOv2 ViT-S
        (1024, 768), # 큰 모델
    ]
    
    all_passed = True
    
    for in_ch, out_ch in configs:
        gen_head = GenerationHead(in_channels=in_ch, out_channels=out_ch)
        test_input = torch.randn(2, in_ch, 20, 20)
        output = gen_head(test_input)
        
        passed = (output.shape == (2, out_ch, 20, 20))
        status = "✅ PASS" if passed else "❌ FAIL"
        
        print(f"{in_ch} → {out_ch}: {output.shape} {status}")
        
        if not passed:
            all_passed = False
    
    return all_passed


def run_all_tests():
    """모든 테스트 실행"""
    print("\n" + "🔬" * 40)
    print("Generation Head Unit Tests")
    print("🔬" * 40)
    
    results = {
        "출력 Shape": test_output_shape(),
        "Gradient 흐름": test_gradient_flow(),
        "파라미터 수": test_parameter_count(),
        "BatchNorm 옵션": test_batchnorm_option(),
        "다양한 채널 설정": test_different_channel_configs(),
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
