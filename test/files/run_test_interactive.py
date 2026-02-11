#!/usr/bin/env python3
"""
대화형 테스트 실행 스크립트
대장/위 모델 선택 가능
"""

import os
import subprocess
import sys


def check_checkpoint(path):
    """체크포인트 파일 존재 확인"""
    if os.path.exists(path):
        return True
    
    # epoch5, epoch10 등 대체 파일 찾기
    dirname = os.path.dirname(path)
    if os.path.exists(dirname):
        pth_files = [f for f in os.listdir(dirname) if f.endswith('.pth')]
        if pth_files:
            print(f"\n💡 Available checkpoints in {dirname}:")
            for f in sorted(pth_files):
                print(f"   - {f}")
            return False
    
    return False


def main():
    print("\n" + "="*60)
    print("의료 영상 Segmentation 모델 테스트")
    print("="*60)
    
    # 1. 모델 선택
    print("\n🔍 Select Model to Test:")
    print("1. Colon model (대장)")
    print("2. Stomach model (위)")
    print("3. Custom checkpoint path")
    
    choice = input("\nEnter choice (1/2/3): ").strip()
    
    if choice == "1":
        checkpoint = "/Users/admin/Downloads/medical_segmentation/outputs/colon_seg/model_epoch10.pth"
        organ = "대장"
        output_dir = "outputs/test_colon"
    elif choice == "2":
        checkpoint = "/Users/admin/Downloads/medical_segmentation/outputs/stomach_seg/model_epoch10.pth"
        organ = "위"
        output_dir = "outputs/test_stomach"
    elif choice == "3":
        checkpoint = input("Enter checkpoint path: ").strip()
        organ = input("Enter organ type (대장/위): ").strip()
        output_dir = input("Enter output directory (default: outputs/test_custom): ").strip()
        if not output_dir:
            output_dir = "outputs/test_custom"
    else:
        print("❌ Invalid choice!")
        return
    
    # 체크포인트 확인
    if not check_checkpoint(checkpoint):
        print(f"\n❌ Checkpoint not found: {checkpoint}")
        return
    
    print(f"\n✅ Using checkpoint: {checkpoint}")
    print(f"✅ Testing organ: {organ}")
    
    # 2. 데이터셋 선택
    print("\n📁 Select Dataset:")
    print("1. Training data (1.Training)")
    print("2. Validation data (2.Validation) - 추천!")
    
    data_choice = input("\nEnter choice (1/2): ").strip()
    
    if data_choice == "2":
        image_root = "/Users/admin/Downloads/datasets/2.Validation/1.원천데이터"
        label_root = "/Users/admin/Downloads/datasets/2.Validation/2.라벨링데이터"
        print("✅ Using Validation dataset")
    else:
        image_root = "/Users/admin/Downloads/datasets/1.Training/1.원천데이터"
        label_root = "/Users/admin/Downloads/datasets/1.Training/2.라벨링데이터"
        print("✅ Using Training dataset")
    
    # 3. 설정
    print("\n⚙️ Configuration (press Enter for defaults)")
    
    img_size = input("Image size (default: 384): ").strip()
    img_size = int(img_size) if img_size else 384
    
    score_threshold = input("Score threshold (default: 0.5): ").strip()
    score_threshold = float(score_threshold) if score_threshold else 0.5
    
    iou_threshold = input("IoU threshold (default: 0.5): ").strip()
    iou_threshold = float(iou_threshold) if iou_threshold else 0.5
    
    max_samples = input("Max test samples (default: 100, 'all' for entire dataset): ").strip()
    if max_samples.lower() == 'all':
        max_samples = None
    elif max_samples:
        max_samples = int(max_samples)
    else:
        max_samples = 100
    
    batch_size = input("Batch size (default: 4): ").strip()
    batch_size = int(batch_size) if batch_size else 4
    
    # 3. 확인
    print("\n" + "="*60)
    print("Test Configuration Summary")
    print("="*60)
    print(f"Checkpoint:       {checkpoint}")
    print(f"Organ:            {organ}")
    print(f"Dataset:          {image_root}")
    print(f"Image size:       {img_size}x{img_size}")
    print(f"Score threshold:  {score_threshold}")
    print(f"IoU threshold:    {iou_threshold}")
    print(f"Max samples:      {max_samples if max_samples else 'All'}")
    print(f"Batch size:       {batch_size}")
    print(f"Output directory: {output_dir}")
    print("="*60)
    
    confirm = input("\n▶ Start test? (y/n): ").strip().lower()
    if confirm != 'y':
        print("❌ Test cancelled.")
        return
    
    # 4. 실행
    print("\n🚀 Starting test...\n")
    
    cmd = [
        "python3", "test_medical_seg.py",
        "--checkpoint", checkpoint,
        "--organ", organ,
        "--image-root", image_root,
        "--label-root", label_root,
        "--img-size", str(img_size),
        "--score-threshold", str(score_threshold),
        "--iou-threshold", str(iou_threshold),
        "--batch-size", str(batch_size),
        "--num-workers", "0",  # 멀티프로세싱 문제 방지
        "--output-dir", output_dir
    ]
    
    if max_samples:
        cmd.extend(["--max-samples", str(max_samples)])
    
    try:
        subprocess.run(cmd, check=True)
        
        print("\n" + "="*60)
        print("✅ Test Completed Successfully!")
        print("="*60)
        print(f"\n📊 Results saved to: {output_dir}/")
        print("\nGenerated files:")
        print("  📄 test_results.json          - 전체 평가 지표")
        print("  📈 confusion_matrix.png       - 혼동 행렬")
        print("  📊 iou_distribution.png       - IoU 분포 그래프")
        print("  📝 classification_report.txt  - 클래스별 상세 리포트")
        print("\n" + "="*60)
        
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Test failed with error code {e.returncode}")
    except KeyboardInterrupt:
        print("\n\n⚠️ Test interrupted by user.")
    except Exception as e:
        print(f"\n❌ Error: {e}")


if __name__ == "__main__":
    main()