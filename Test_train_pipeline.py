#!/usr/bin/env python3
"""
대장/위 Classification 모델 동시 학습 + 검증 파이프라인
전체 프로세스 자동화!
"""

import subprocess
import multiprocessing
import time
from datetime import datetime
import os
import json
from tqdm import tqdm

def train_model(organ, model_name, epochs, batch_size, output_dir):
    """
    단일 모델 학습
    
    Returns:
        tuple: (success, best_val_acc, training_time)
    """
    print(f"\n{'='*60}")
    print(f"🚀 [{organ}] Training started...")
    print(f"{'='*60}\n")
    
    start_time = time.time()
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    
    cmd = [
        "python3", "/Users/admin/Downloads/medical_segmentation/test/files/train_classification.py",
        "--organ", organ,
        "--model", model_name,
        "--num-epochs", str(epochs),
        "--batch-size", str(batch_size),
        "--img-size", "224",
        "--lr", "0.001",
        "--pretrained",
        "--output-dir", output_dir,
        "--num-workers", "0"
    ]
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True
        )
        
        elapsed = time.time() - start_time
        
        # 학습 결과에서 최고 정확도 추출
        best_val_acc = 0.0
        for line in result.stdout.split('\n'):
            if 'Best model saved' in line and 'Val Acc:' in line:
                try:
                    acc_str = line.split('Val Acc:')[1].strip().rstrip('%)')
                    best_val_acc = float(acc_str)
                except:
                    pass
        
        print(f"\n{'='*60}")
        print(f"✅ [{organ}] Training completed!")
        print(f"⏱️  Time: {elapsed/60:.1f} minutes")
        print(f"🎯 Best Val Accuracy: {best_val_acc:.2f}%")
        print(f"📂 Saved to: {output_dir}")
        print(f"{'='*60}\n")
        
        return True, best_val_acc, elapsed
            
    except subprocess.CalledProcessError as e:
        print(f"\n❌ [{organ}] Training failed!")
        print(f"Error: {e.stderr}")
        return False, 0.0, 0.0
    except Exception as e:
        print(f"\n❌ [{organ}] Error: {e}")
        return False, 0.0, 0.0


def test_model(organ, model_name, checkpoint_path, output_dir):
    """
    단일 모델 테스트 (Validation 데이터)
    
    Returns:
        tuple: (success, accuracy, results_dict)
    """
    print(f"\n{'='*60}")
    print(f"🧪 [{organ}] Testing started...")
    print(f"{'='*60}\n")
    
    start_time = time.time()
    
    cmd = [
        "python3", "//Users/admin/Downloads/medical_segmentation/test/files/test_classification.py",
        "--checkpoint", checkpoint_path,
        "--model", model_name,
        "--organ", organ,
        "--image-root", "/Users/admin/Downloads/datasets/2.Validation/1.원천데이터",
        "--img-size", "224",
        "--batch-size", "32",
        "--num-workers", "4",
        "--output-dir", output_dir
    ]
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True
        )
        
        elapsed = time.time() - start_time
        
        # 테스트 결과 로드
        results_file = os.path.join(output_dir, "test_results.json")
        
        if os.path.exists(results_file):
            with open(results_file, 'r', encoding='utf-8') as f:
                results = json.load(f)
            
            accuracy = results.get('accuracy', 0.0)
            
            print(f"\n{'='*60}")
            print(f"✅ [{organ}] Testing completed!")
            print(f"⏱️  Time: {elapsed:.1f} seconds")
            print(f"🎯 Test Accuracy: {accuracy:.2f}%")
            print(f"📂 Results: {output_dir}")
            print(f"{'='*60}\n")
            
            return True, accuracy, results
        else:
            print(f"⚠️  [{organ}] Results file not found")
            return True, 0.0, {}
            
    except subprocess.CalledProcessError as e:
        print(f"\n❌ [{organ}] Testing failed!")
        print(f"Error: {e.stderr}")
        return False, 0.0, {}
    except Exception as e:
        print(f"\n❌ [{organ}] Error: {e}")
        return False, 0.0, {}


def train_and_test_organ(organ, model_name, epochs, batch_size):
    """
    하나의 장기에 대해 학습 + 테스트 수행
    
    Returns:
        dict: 결과 정보
    """
    output_dir = f"outputs/classification_{organ}_{model_name}_full"
    test_dir = f"outputs/test_classification_{organ}"
    
    # 1. 학습
    train_success, best_val_acc, train_time = train_model(
        organ, model_name, epochs, batch_size, output_dir
    )
    
    if not train_success:
        return {
            'organ': organ,
            'train_success': False,
            'test_success': False
        }
    
    # 2. 테스트
    checkpoint = os.path.join(output_dir, "best_model.pth")
    
    test_success, test_acc, test_results = test_model(
        organ, model_name, checkpoint, test_dir
    )
    
    return {
        'organ': organ,
        'train_success': train_success,
        'train_time_minutes': train_time / 60,
        'best_val_acc': best_val_acc,
        'test_success': test_success,
        'test_accuracy': test_acc,
        'test_results': test_results,
        'checkpoint_path': checkpoint,
        'test_output_dir': test_dir
    }


def run_parallel(organs, model_name, epochs, batch_size):
    """병렬 실행"""
    print("\n" + "="*60)
    print("🔥 PARALLEL TRAINING + TESTING")
    print("="*60)
    print(f"Model: {model_name}")
    print(f"Organs: {', '.join(organs)}")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60 + "\n")
    
    # 병렬 실행
    with multiprocessing.Pool(processes=len(organs)) as pool:
        results = pool.starmap(
            train_and_test_organ,
            [(organ, model_name, epochs, batch_size) for organ in organs]
        )
    
    return results


def run_sequential(organs, model_name, epochs, batch_size):
    """순차 실행"""
    print("\n" + "="*60)
    print("🔄 SEQUENTIAL TRAINING + TESTING")
    print("="*60)
    print(f"Model: {model_name}")
    print(f"Organs: {', '.join(organs)}")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60 + "\n")
    
    results = []
    
    for i, organ in enumerate(organs, 1):
        print(f"\n{'='*60}")
        print(f"Processing {i}/{len(organs)}: {organ}")
        print(f"{'='*60}\n")
        
        result = train_and_test_organ(organ, model_name, epochs, batch_size)
        results.append(result)
    
    return results


def print_final_summary(results, total_time):
    """최종 결과 요약"""
    print("\n" + "="*60)
    print("📊 FINAL RESULTS SUMMARY")
    print("="*60)
    
    for result in results:
        organ = result['organ']
        print(f"\n🏥 {organ}")
        print("-" * 60)
        
        if result['train_success']:
            print(f"  ✅ Training: Success")
            print(f"     Time: {result['train_time_minutes']:.1f} minutes")
            print(f"     Best Val Acc: {result['best_val_acc']:.2f}%")
        else:
            print(f"  ❌ Training: Failed")
        
        if result['test_success']:
            print(f"  ✅ Testing: Success")
            print(f"     Test Acc: {result['test_accuracy']:.2f}%")
            
            if 'test_results' in result and 'per_class_accuracy' in result['test_results']:
                print(f"     Per-class accuracy:")
                for class_name, acc in result['test_results']['per_class_accuracy'].items():
                    print(f"       {class_name}: {acc:.2f}%")
        else:
            print(f"  ❌ Testing: Failed")
        
        if result['train_success']:
            print(f"  📂 Model: {result['checkpoint_path']}")
            if result['test_success']:
                print(f"  📊 Results: {result['test_output_dir']}")
    
    print("\n" + "="*60)
    print(f"⏱️  Total time: {total_time/60:.1f} minutes")
    print(f"✅ Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60 + "\n")
    
    # JSON 저장
    summary_file = f"outputs/training_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    os.makedirs("outputs", exist_ok=True)
    
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump({
            'results': results,
            'total_time_minutes': total_time / 60,
            'timestamp': datetime.now().isoformat()
        }, f, indent=2, ensure_ascii=False)
    
    print(f"💾 Summary saved to: {summary_file}\n")


def main():
    print("\n" + "="*60)
    print("🏥 의료 영상 Classification 전체 파이프라인")
    print("   (학습 + 검증 자동화)")
    print("="*60)
    
    # 1. 실행 모드
    print("\n⚙️  Execution Mode:")
    print("1. Parallel (병렬 - 빠름, 메모리 많이 사용)")
    print("2. Sequential (순차 - 느림, 안정적)")
    
    mode = input("\nSelect mode (1/2, default=1): ").strip() or "1"
    
    # 2. 모델 선택
    print("\n🎯 Select Model:")
    print("1. ResNet18 (추천 - 빠르고 정확)")
    print("2. ResNet50 (더 정확, 느림)")
    print("3. EfficientNet-B0 (효율적)")
    print("4. EfficientNet-B1 (정확도 최고)")
    
    model_choice = input("\nEnter choice (1/2/3/4, default=1): ").strip() or "1"
    
    model_map = {
        "1": "resnet18",
        "2": "resnet50",
        "3": "efficientnet_b0",
        "4": "efficientnet_b1"
    }
    
    model_name = model_map.get(model_choice, "resnet18")
    
    # 3. 학습 설정
    print("\n📝 Training Configuration:")
    
    epochs_input = input("Number of epochs (default=30): ").strip()
    epochs = int(epochs_input) if epochs_input else 30
    
    batch_input = input("Batch size (default=32): ").strip()
    batch_size = int(batch_input) if batch_input else 32
    
    # 4. 장기 선택
    print("\n🏥 Select Organs:")
    print("1. Both (대장 + 위)")
    print("2. Colon only (대장)")
    print("3. Stomach only (위)")
    
    organ_choice = input("\nEnter choice (1/2/3, default=1): ").strip() or "1"
    
    if organ_choice == "2":
        organs = ["대장"]
    elif organ_choice == "3":
        organs = ["위"]
    else:
        organs = ["대장", "위"]
    
    # 5. 확인
    print("\n" + "="*60)
    print("📋 Configuration Summary")
    print("="*60)
    print(f"Execution: {'Parallel' if mode == '1' else 'Sequential'}")
    print(f"Model: {model_name}")
    print(f"Organs: {', '.join(organs)}")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Steps: Training → Validation Testing")
    
    if mode == "1":
        estimated_time = 30 * len(organs)
    else:
        estimated_time = 30 * len(organs)
    
    print(f"Estimated time: ~{estimated_time} minutes")
    print("="*60)
    
    confirm = input("\n▶ Start pipeline? (y/n): ").strip().lower()
    if confirm != 'y':
        print("❌ Cancelled.")
        return
    
    # 6. 실행
    print("\n🚀 Starting pipeline...\n")
    
    start_time = time.time()
    
    if mode == "1":
        results = run_parallel(organs, model_name, epochs, batch_size)
    else:
        results = run_sequential(organs, model_name, epochs, batch_size)
    
    total_time = time.time() - start_time
    
    # 7. 최종 결과
    print_final_summary(results, total_time)
    
    # 8. 다음 단계 안내
    print("📌 Next Steps:")
    print("   1. Check confusion matrices in test output directories")
    print("   2. Review per-class accuracies")
    print("   3. Compare colon vs stomach performance")
    print("   4. Use best models for inference\n")


if __name__ == "__main__":
    main()