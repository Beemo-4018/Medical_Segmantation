#!/usr/bin/env python3
"""
Classification 모델 테스트 스크립트
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import argparse
import os
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import json

from Medical_classification_dataset import MedicalClassificationDataset, get_transforms
from train_classification import get_model


def test_model(model, dataloader, device, class_names):
    """모델 테스트 및 평가"""
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Testing"):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    accuracy = 100. * correct / total
    
    return np.array(all_preds), np.array(all_labels), np.array(all_probs), accuracy


def plot_confusion_matrix(y_true, y_pred, class_names, output_path):
    """Confusion Matrix 시각화"""
    # 한글 폰트 설정
    try:
        plt.rcParams['font.family'] = 'AppleGothic'
        plt.rcParams['axes.unicode_minus'] = False
    except:
        pass
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix', fontsize=14, weight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"📈 Confusion matrix saved to: {output_path}")


def plot_class_probabilities(probs, labels, class_names, output_path):
    """클래스별 확률 분포"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for i, class_name in enumerate(class_names):
        # 해당 클래스의 확률만 추출
        class_probs = probs[:, i]
        
        # 실제 레이블이 해당 클래스인 경우
        true_class = class_probs[labels == i]
        # 실제 레이블이 다른 클래스인 경우
        false_class = class_probs[labels != i]
        
        axes[i].hist(true_class, bins=30, alpha=0.7, label='True', color='green')
        axes[i].hist(false_class, bins=30, alpha=0.7, label='False', color='red')
        axes[i].set_xlabel('Probability', fontsize=10)
        axes[i].set_ylabel('Frequency', fontsize=10)
        axes[i].set_title(f'{class_name}', fontsize=12, weight='bold')
        axes[i].legend()
        axes[i].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"📊 Probability distribution saved to: {output_path}")


def main(args):
    # Device 설정
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"🖥️ Using CUDA")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print(f"🖥️ Using MPS")
    else:
        device = torch.device("cpu")
        print(f"🖥️ Using CPU")
    
    # 클래스 이름
    class_names = ['궤양', '암', '용종']
    
    # 데이터셋 로드
    print("\n" + "="*60)
    print("Loading Test Dataset")
    print("="*60)
    
    test_transform = get_transforms(img_size=args.img_size, is_training=False)
    
    test_dataset = MedicalClassificationDataset(
        image_root=args.image_root,
        organ_type=args.organ,
        transform=test_transform,
        max_samples=args.max_samples
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )
    
    # 모델 로드
    print("\n" + "="*60)
    print("Loading Model")
    print("="*60)
    
    model = get_model(
        model_name=args.model,
        num_classes=3,
        pretrained=False
    )
    
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print(f"✅ Model loaded from: {args.checkpoint}")
    print(f"   Epoch: {checkpoint.get('epoch', 'unknown')}")
    if 'val_acc' in checkpoint:
        print(f"   Val Accuracy: {checkpoint['val_acc']:.2f}%")
    
    # 테스트
    print("\n" + "="*60)
    print("Running Test")
    print("="*60)
    print()
    
    predictions, labels, probs, accuracy = test_model(model, test_loader, device, class_names)
    
    # 결과 출력
    print("\n" + "="*60)
    print("TEST RESULTS")
    print("="*60)
    print(f"\n🎯 Overall Accuracy: {accuracy:.2f}%")
    print(f"   Correct: {(predictions == labels).sum()}/{len(labels)}")
    
    # Classification report
    print("\n" + "="*60)
    print("CLASSIFICATION REPORT")
    print("="*60)
    report = classification_report(labels, predictions, target_names=class_names)
    print(report)
    
    # 클래스별 정확도
    print("\n📊 Per-Class Accuracy:")
    for i, class_name in enumerate(class_names):
        class_mask = labels == i
        class_acc = (predictions[class_mask] == labels[class_mask]).sum() / class_mask.sum()
        print(f"   {class_name}: {class_acc*100:.2f}%")
    
    # 결과 저장
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Confusion Matrix
    cm_path = os.path.join(args.output_dir, 'confusion_matrix.png')
    plot_confusion_matrix(labels, predictions, class_names, cm_path)
    
    # Probability Distribution
    prob_path = os.path.join(args.output_dir, 'probability_distribution.png')
    plot_class_probabilities(probs, labels, class_names, prob_path)
    
    # JSON 저장
    results = {
        'accuracy': float(accuracy),
        'total_samples': int(len(labels)),
        'correct': int((predictions == labels).sum()),
        'per_class_accuracy': {}
    }
    
    for i, class_name in enumerate(class_names):
        class_mask = labels == i
        class_acc = (predictions[class_mask] == labels[class_mask]).sum() / class_mask.sum()
        results['per_class_accuracy'][class_name] = float(class_acc * 100)
    
    json_path = os.path.join(args.output_dir, 'test_results.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n📄 Results saved to: {json_path}")
    
    # Classification report 텍스트 저장
    report_path = os.path.join(args.output_dir, 'classification_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"📄 Report saved to: {report_path}")
    
    print("\n✅ Test completed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Test Classification Model')
    
    # 데이터 경로
    parser.add_argument('--image-root', type=str,
                    default='/Users/admin/Downloads/datasets/1.Training/1.원천데이터',
                    help='Path to image root directory')
    
    # 모델 설정
    parser.add_argument('--checkpoint', type=str, required=True,
                    help='Path to model checkpoint')
    parser.add_argument('--model', type=str,
                    choices=['resnet18', 'resnet50', 'efficientnet_b0', 'efficientnet_b1'],
                    default='resnet18',
                    help='Model architecture')
    parser.add_argument('--organ', type=str,
                    choices=['대장', '위'],
                    default='위',
                    help='Organ type')
    
    # 테스트 설정
    parser.add_argument('--img-size', type=int, default=224,
                    help='Image size (default: 224)')
    parser.add_argument('--max-samples', type=int, default=None,
                    help='Maximum test samples')
    parser.add_argument('--batch-size', type=int, default=32,
                    help='Batch size (default: 32)')
    parser.add_argument('--num-workers', type=int, default=2,
                    help='Number of workers (default: 2)')
    
    # 출력 설정
    parser.add_argument('--output-dir', type=str,
                    default='outputs/classification_test',
                    help='Output directory')
    
    args = parser.parse_args()
    
    # 설정 출력
    print("\n" + "="*60)
    print("Test Configuration")
    print("="*60)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Model: {args.model}")
    print(f"Organ: {args.organ}")
    print(f"Image size: {args.img_size}")
    print(f"Output: {args.output_dir}")
    print("="*60)
    
    main(args)