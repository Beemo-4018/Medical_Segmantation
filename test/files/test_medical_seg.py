#!/usr/bin/env python3
"""
의료 영상 Segmentation Test 스크립트
대장/위 모델 모두 지원 - 정량적 평가 지표 계산
"""

import torch
import os
import argparse
import numpy as np
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from tqdm import tqdm
from collections import defaultdict
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# Import dataset
import sys
import os

# 현재 디렉토리를 sys.path에 추가
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Dataset import
try:
    from datasets.medical_folder_dataset2 import MedicalFolderDataset, collate_fn_filter_empty
except ImportError:
    try:
        from datasets.medical_folder_dataset2 import MedicalFolderDataset, collate_fn_filter_empty
    except ImportError:
        print("❌ Error: Cannot find medical_folder_dataset2.py")
        print("💡 Please ensure medical_folder_dataset2.py is in:")
        print("   1. The same directory as this script")
        print("   2. Or in a 'datasets' folder")
        sys.exit(1)


def get_model(num_classes, checkpoint_path, device):
    """학습된 Mask R-CNN 모델 로드"""
    model = maskrcnn_resnet50_fpn(weights=None)
    
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        in_features_mask, 256, num_classes
    )
    
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"✅ Model loaded from: {checkpoint_path}")
    print(f"   Epoch: {checkpoint.get('epoch', 'unknown')}")
    if 'val_loss' in checkpoint:
        print(f"   Val Loss: {checkpoint['val_loss']:.4f}")
    
    return model


def normalize_class_name(name):
    """클래스 이름 정규화"""
    import re
    import unicodedata
    name = str(name).strip()
    if '(' in name:
        name = name.split('(')[0].strip()
    name = re.sub(r'\s+', '', name)
    name = unicodedata.normalize('NFC', name)
    return name


def calculate_iou(box1, box2):
    """두 bounding box의 IoU 계산"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0


def calculate_mask_iou(mask1, mask2):
    """두 mask의 IoU 계산"""
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    return intersection / union if union > 0 else 0


def evaluate_detection(predictions, ground_truth, iou_threshold=0.5):
    """Detection 평가 (박스 기준)"""
    pred_boxes = predictions['boxes'].cpu().numpy()
    pred_labels = predictions['labels'].cpu().numpy()
    pred_scores = predictions['scores'].cpu().numpy()
    
    gt_boxes = ground_truth['boxes'].cpu().numpy()
    gt_labels = ground_truth['labels'].cpu().numpy()
    
    # IoU 행렬 계산
    iou_matrix = np.zeros((len(pred_boxes), len(gt_boxes)))
    for i, pred_box in enumerate(pred_boxes):
        for j, gt_box in enumerate(gt_boxes):
            iou_matrix[i, j] = calculate_iou(pred_box, gt_box)
    
    # 매칭
    matched_gt = set()
    tp, fp = 0, 0
    matched_pairs = []
    
    # Score 순으로 정렬
    sorted_indices = np.argsort(-pred_scores)
    
    for pred_idx in sorted_indices:
        if len(gt_boxes) == 0:
            fp += 1
            continue
        
        # 가장 높은 IoU를 가진 GT 찾기
        gt_ious = iou_matrix[pred_idx]
        best_gt_idx = np.argmax(gt_ious)
        best_iou = gt_ious[best_gt_idx]
        
        # IoU threshold 및 클래스 일치 확인
        if best_iou >= iou_threshold and best_gt_idx not in matched_gt:
            if pred_labels[pred_idx] == gt_labels[best_gt_idx]:
                tp += 1
                matched_gt.add(best_gt_idx)
                matched_pairs.append({
                    'pred_idx': pred_idx,
                    'gt_idx': best_gt_idx,
                    'iou': best_iou,
                    'score': pred_scores[pred_idx]
                })
            else:
                fp += 1
        else:
            fp += 1
    
    fn = len(gt_boxes) - len(matched_gt)
    
    return tp, fp, fn, matched_pairs


def evaluate_segmentation(predictions, ground_truth, iou_threshold=0.5):
    """Segmentation 평가 (마스크 기준)"""
    pred_masks = predictions['masks'].cpu().numpy()
    pred_labels = predictions['labels'].cpu().numpy()
    pred_scores = predictions['scores'].cpu().numpy()
    
    gt_masks = ground_truth['masks'].cpu().numpy()
    gt_labels = ground_truth['labels'].cpu().numpy()
    
    if len(pred_masks) == 0 or len(gt_masks) == 0:
        return 0, len(pred_masks), len(gt_masks), []
    
    # Mask IoU 행렬 계산
    iou_matrix = np.zeros((len(pred_masks), len(gt_masks)))
    for i, pred_mask in enumerate(pred_masks):
        for j, gt_mask in enumerate(gt_masks):
            iou_matrix[i, j] = calculate_mask_iou(pred_mask[0] > 0.5, gt_mask > 0.5)
    
    # 매칭
    matched_gt = set()
    tp, fp = 0, 0
    matched_pairs = []
    
    sorted_indices = np.argsort(-pred_scores)
    
    for pred_idx in sorted_indices:
        gt_ious = iou_matrix[pred_idx]
        best_gt_idx = np.argmax(gt_ious)
        best_iou = gt_ious[best_gt_idx]
        
        if best_iou >= iou_threshold and best_gt_idx not in matched_gt:
            if pred_labels[pred_idx] == gt_labels[best_gt_idx]:
                tp += 1
                matched_gt.add(best_gt_idx)
                matched_pairs.append({
                    'pred_idx': pred_idx,
                    'gt_idx': best_gt_idx,
                    'iou': best_iou,
                    'score': pred_scores[pred_idx]
                })
            else:
                fp += 1
        else:
            fp += 1
    
    fn = len(gt_masks) - len(matched_gt)
    
    return tp, fp, fn, matched_pairs


def test_model(model, dataloader, device, class_names, score_threshold=0.5, 
            iou_threshold=0.5, output_dir='outputs/test_results'):
    """모델 테스트 및 평가"""
    
    model.eval()
    
    # 전체 통계
    detection_stats = {'tp': 0, 'fp': 0, 'fn': 0}
    segmentation_stats = {'tp': 0, 'fp': 0, 'fn': 0}
    
    # 클래스별 통계
    class_detection_stats = defaultdict(lambda: {'tp': 0, 'fp': 0, 'fn': 0})
    class_segmentation_stats = defaultdict(lambda: {'tp': 0, 'fp': 0, 'fn': 0})
    
    # Confusion matrix용 데이터
    y_true = []
    y_pred = []
    
    # IoU 분포
    all_box_ious = []
    all_mask_ious = []
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*60)
    print("Running Test")
    print("="*60)
    print(f"Score threshold: {score_threshold}")
    print(f"IoU threshold: {iou_threshold}\n")
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc="Testing")):
            if batch is None:
                continue
            
            images, targets = batch
            images = [img.to(device) for img in images]
            
            # Inference
            predictions = model(images)
            
            # 각 이미지에 대해 평가
            for i, (pred, target) in enumerate(zip(predictions, targets)):
                # Score threshold 적용
                keep = pred['scores'] >= score_threshold
                filtered_pred = {
                    'boxes': pred['boxes'][keep],
                    'labels': pred['labels'][keep],
                    'scores': pred['scores'][keep],
                    'masks': pred['masks'][keep]
                }
                
                # Detection 평가
                det_tp, det_fp, det_fn, det_matches = evaluate_detection(
                    filtered_pred, target, iou_threshold
                )
                detection_stats['tp'] += det_tp
                detection_stats['fp'] += det_fp
                detection_stats['fn'] += det_fn
                
                # Segmentation 평가
                seg_tp, seg_fp, seg_fn, seg_matches = evaluate_segmentation(
                    filtered_pred, target, iou_threshold
                )
                segmentation_stats['tp'] += seg_tp
                segmentation_stats['fp'] += seg_fp
                segmentation_stats['fn'] += seg_fn
                
                # IoU 수집
                for match in det_matches:
                    all_box_ious.append(match['iou'])
                for match in seg_matches:
                    all_mask_ious.append(match['iou'])
                
                # Confusion matrix용 데이터 수집 (이미지 레벨)
                # GT 중 가장 많이 나타나는 클래스 사용
                gt_labels = target['labels'].cpu().numpy()
                if len(gt_labels) > 0:
                    from collections import Counter
                    most_common_gt = Counter(gt_labels).most_common(1)[0][0]
                    gt_class = class_names.get(int(most_common_gt), 'unknown')
                    y_true.append(gt_class)
                    
                    # 예측도 가장 높은 score 사용
                    pred_labels = filtered_pred['labels'].cpu().numpy()
                    if len(pred_labels) > 0:
                        best_pred_idx = filtered_pred['scores'].argmax()
                        best_pred_label = int(pred_labels[best_pred_idx])
                        pred_class = class_names.get(best_pred_label, 'unknown')
                        y_pred.append(pred_class)
                    else:
                        y_pred.append('no_detection')
    
    # 결과 계산
    results = calculate_metrics(
        detection_stats, segmentation_stats,
        class_detection_stats, class_segmentation_stats,
        y_true, y_pred, all_box_ious, all_mask_ious,
        class_names, output_dir
    )
    
    return results


def calculate_metrics(detection_stats, segmentation_stats, 
                    class_detection_stats, class_segmentation_stats,
                    y_true, y_pred, all_box_ious, all_mask_ious,
                    class_names, output_dir):
    """평가 지표 계산 및 시각화"""
    
    results = {}
    
    # Detection 지표
    det_tp = detection_stats['tp']
    det_fp = detection_stats['fp']
    det_fn = detection_stats['fn']
    
    det_precision = det_tp / (det_tp + det_fp) if (det_tp + det_fp) > 0 else 0
    det_recall = det_tp / (det_tp + det_fn) if (det_tp + det_fn) > 0 else 0
    det_f1 = 2 * (det_precision * det_recall) / (det_precision + det_recall) if (det_precision + det_recall) > 0 else 0
    
    results['detection'] = {
        'precision': det_precision,
        'recall': det_recall,
        'f1_score': det_f1,
        'tp': det_tp,
        'fp': det_fp,
        'fn': det_fn
    }
    
    # Segmentation 지표
    seg_tp = segmentation_stats['tp']
    seg_fp = segmentation_stats['fp']
    seg_fn = segmentation_stats['fn']
    
    seg_precision = seg_tp / (seg_tp + seg_fp) if (seg_tp + seg_fp) > 0 else 0
    seg_recall = seg_tp / (seg_tp + seg_fn) if (seg_tp + seg_fn) > 0 else 0
    seg_f1 = 2 * (seg_precision * seg_recall) / (seg_precision + seg_recall) if (seg_precision + seg_recall) > 0 else 0
    
    results['segmentation'] = {
        'precision': seg_precision,
        'recall': seg_recall,
        'f1_score': seg_f1,
        'tp': seg_tp,
        'fp': seg_fp,
        'fn': seg_fn
    }
    
    # IoU 통계
    if all_box_ious:
        results['box_iou'] = {
            'mean': np.mean(all_box_ious),
            'median': np.median(all_box_ious),
            'std': np.std(all_box_ious)
        }
    
    if all_mask_ious:
        results['mask_iou'] = {
            'mean': np.mean(all_mask_ious),
            'median': np.median(all_mask_ious),
            'std': np.std(all_mask_ious)
        }
    
    # 결과 출력
    print("\n" + "="*60)
    print("TEST RESULTS")
    print("="*60)
    
    print("\n📦 DETECTION (Bounding Box)")
    print(f"   Precision: {det_precision:.4f}")
    print(f"   Recall:    {det_recall:.4f}")
    print(f"   F1-Score:  {det_f1:.4f}")
    print(f"   TP: {det_tp}, FP: {det_fp}, FN: {det_fn}")
    
    print("\n🎭 SEGMENTATION (Mask)")
    print(f"   Precision: {seg_precision:.4f}")
    print(f"   Recall:    {seg_recall:.4f}")
    print(f"   F1-Score:  {seg_f1:.4f}")
    print(f"   TP: {seg_tp}, FP: {seg_fp}, FN: {seg_fn}")
    
    if all_box_ious:
        print(f"\n📏 Box IoU")
        print(f"   Mean:   {results['box_iou']['mean']:.4f}")
        print(f"   Median: {results['box_iou']['median']:.4f}")
        print(f"   Std:    {results['box_iou']['std']:.4f}")
    
    if all_mask_ious:
        print(f"\n🎨 Mask IoU")
        print(f"   Mean:   {results['mask_iou']['mean']:.4f}")
        print(f"   Median: {results['mask_iou']['median']:.4f}")
        print(f"   Std:    {results['mask_iou']['std']:.4f}")
    
    print("="*60 + "\n")
    
    # Confusion Matrix 생성
    if len(y_true) > 0 and len(y_pred) > 0:
        plot_confusion_matrix(y_true, y_pred, output_dir)
    
    # IoU 분포 시각화
    if all_box_ious and all_mask_ious:
        plot_iou_distribution(all_box_ious, all_mask_ious, output_dir)
    
    # 결과 JSON 저장
    save_path = os.path.join(output_dir, 'test_results.json')
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"📊 Results saved to: {save_path}")
    
    return results


def plot_confusion_matrix(y_true, y_pred, output_dir):
    """Confusion Matrix 시각화"""
    # 한글 폰트 설정
    try:
        plt.rcParams['font.family'] = 'AppleGothic'
        plt.rcParams['axes.unicode_minus'] = False
    except:
        pass
    
    # 정규화
    y_true_norm = [normalize_class_name(y) for y in y_true]
    y_pred_norm = [normalize_class_name(y) for y in y_pred]
    
    # Confusion matrix 계산
    labels = sorted(set(y_true_norm + y_pred_norm))
    cm = confusion_matrix(y_true_norm, y_pred_norm, labels=labels)
    
    # 시각화
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels)
    plt.title('Confusion Matrix', fontsize=14, weight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, 'confusion_matrix.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"📈 Confusion matrix saved to: {save_path}")
    
    # Classification report
    report = classification_report(y_true_norm, y_pred_norm, labels=labels, zero_division=0)
    print("\n" + "="*60)
    print("CLASSIFICATION REPORT")
    print("="*60)
    print(report)
    
    # Report를 파일로 저장
    report_path = os.path.join(output_dir, 'classification_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"📄 Report saved to: {report_path}")


def plot_iou_distribution(box_ious, mask_ious, output_dir):
    """IoU 분포 시각화"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Box IoU
    axes[0].hist(box_ious, bins=30, alpha=0.7, color='blue', edgecolor='black')
    axes[0].axvline(np.mean(box_ious), color='red', linestyle='--', 
                    label=f'Mean: {np.mean(box_ious):.3f}')
    axes[0].set_xlabel('IoU', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].set_title('Box IoU Distribution', fontsize=13, weight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Mask IoU
    axes[1].hist(mask_ious, bins=30, alpha=0.7, color='green', edgecolor='black')
    axes[1].axvline(np.mean(mask_ious), color='red', linestyle='--',
                    label=f'Mean: {np.mean(mask_ious):.3f}')
    axes[1].set_xlabel('IoU', fontsize=12)
    axes[1].set_ylabel('Frequency', fontsize=12)
    axes[1].set_title('Mask IoU Distribution', fontsize=13, weight='bold')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'iou_distribution.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"📊 IoU distribution saved to: {save_path}")


def main(args):
    device = torch.device("cpu")
    print(f"🖥️ Using device: {device}\n")
    
    # 클래스 정의
    CLASS_NAMES = {
        0: 'background',
        1: '궤양',
        2: '암',
        3: '용종'
    }
    
    # 모델 로드
    print("="*60)
    print("Loading Model")
    print("="*60)
    
    model = get_model(
        num_classes=len(CLASS_NAMES),
        checkpoint_path=args.checkpoint,
        device=device
    )
    model.to(device)
    model.eval()
    
    # Threshold 설정
    model.roi_heads.score_thresh = 0.05
    model.roi_heads.nms_thresh = 0.5
    
    # 테스트 데이터셋 로드
    print("\n" + "="*60)
    print("Loading Test Dataset")
    print("="*60)
    
    transform = transforms.ToTensor()
    
    test_dataset = MedicalFolderDataset(
        image_root=args.image_root,
        label_root=args.label_root,
        organ_type=args.organ,
        transforms=transform,
        resize=(args.img_size, args.img_size),
        max_samples=args.max_samples
    )
    
    print(f"\n📊 Test dataset size: {len(test_dataset)}")
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn_filter_empty
    )
    
    # 테스트 실행
    results = test_model(
        model, test_loader, device, CLASS_NAMES,
        score_threshold=args.score_threshold,
        iou_threshold=args.iou_threshold,
        output_dir=args.output_dir
    )
    
    print("\n✅ Test completed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Test Mask R-CNN for medical segmentation')
    
    # 데이터 경로
    parser.add_argument('--image-root', type=str,
                    default='/Users/admin/Downloads/datasets/2.Validation/1.원천데이터',
                    help='Path to image root directory')
    parser.add_argument('--label-root', type=str,
                    default='/Users/admin/Downloads/datasets/2.Validation/2.라벨링데이터',
                    help='Path to label root directory')
    
    # 모델 설정
    parser.add_argument('--checkpoint', type=str, required=True,
                    help='Path to model checkpoint (.pth)')
    parser.add_argument('--organ', type=str, 
                    choices=['대장', '위'],
                    default='대장',
                    help='Organ type to test (대장 or 위)')
    
    # 테스트 설정
    parser.add_argument('--img-size', type=int, default=384,
                    help='Image resize size (default: 384)')
    parser.add_argument('--max-samples', type=int, default=None,
                    help='Maximum test samples (default: None = all)')
    parser.add_argument('--batch-size', type=int, default=4,
                    help='Batch size (default: 4)')
    parser.add_argument('--num-workers', type=int, default=0,
                    help='Number of workers (default: 2)')
    
    # 평가 설정
    parser.add_argument('--score-threshold', type=float, default=0.5,
                    help='Score threshold for predictions (default: 0.5)')
    parser.add_argument('--iou-threshold', type=float, default=0.5,
                    help='IoU threshold for matching (default: 0.5)')
    
    # 출력 설정
    parser.add_argument('--output-dir', type=str, 
                    default='outputs/test_colon_results',
                    help='Output directory for results')
    
    args = parser.parse_args()
    
    # 설정 출력
    print("\n" + "="*60)
    print("Test Configuration")
    print("="*60)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Organ: {args.organ}")
    print(f"Image size: {args.img_size}x{args.img_size}")
    print(f"Score threshold: {args.score_threshold}")
    print(f"IoU threshold: {args.iou_threshold}")
    print(f"Output: {args.output_dir}")
    print("="*60 + "\n")
    
    main(args)