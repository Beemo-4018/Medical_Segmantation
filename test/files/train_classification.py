#!/usr/bin/env python3
"""
의료 영상 Classification 학습 스크립트
ResNet, EfficientNet 지원
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import argparse
import os
from tqdm import tqdm
import time
import json

from Medical_classification_dataset import MedicalClassificationDataset, get_transforms


def get_model(model_name, num_classes=3, pretrained=True):
    """
    분류 모델 생성
    
    Args:
        model_name: 'resnet18', 'resnet50', 'efficientnet_b0', 'efficientnet_b1'
        num_classes: 클래스 수
        pretrained: ImageNet pretrained 사용 여부
    """
    if model_name == 'resnet18':
        from torchvision.models import resnet18, ResNet18_Weights
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        
    elif model_name == 'resnet50':
        from torchvision.models import resnet50, ResNet50_Weights
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        
    elif model_name == 'efficientnet_b0':
        from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        
    elif model_name == 'efficientnet_b1':
        from torchvision.models import efficientnet_b1, EfficientNet_B1_Weights
        weights = EfficientNet_B1_Weights.IMAGENET1K_V1 if pretrained else None
        model = efficientnet_b1(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    return model


def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch):
    """1 epoch 학습"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]")
    
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        # Progress bar 업데이트
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100.*correct/total:.2f}%'
        })
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc


def validate(model, dataloader, criterion, device, epoch):
    """Validation"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Val]")
        
        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
    
    val_loss = running_loss / len(dataloader)
    val_acc = 100. * correct / total
    
    return val_loss, val_acc


def main(args):
    # Device 설정
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"🖥️ Using CUDA: {torch.cuda.get_device_name(0)}")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print(f"🖥️ Using MPS (Apple Silicon)")
    else:
        device = torch.device("cpu")
        print(f"🖥️ Using CPU")
    
    # 데이터셋 로드
    print("\n" + "="*60)
    print("Loading Dataset")
    print("="*60)
    
    # Train transform (augmentation 포함)
    train_transform = get_transforms(img_size=args.img_size, is_training=True)
    
    full_dataset = MedicalClassificationDataset(
        image_root=args.image_root,
        organ_type=args.organ,
        transform=train_transform,
        max_samples=args.max_samples
    )
    
    # Train/Val split
    train_size = int(len(full_dataset) * (1 - args.val_split))
    val_size = len(full_dataset) - train_size
    
    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Validation은 augmentation 없이
    val_transform = get_transforms(img_size=args.img_size, is_training=False)
    # Val dataset의 transform 교체
    val_dataset.dataset.transform = val_transform
    
    print(f"\n📊 Split: Train={train_size}, Val={val_size}")
    
    # DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda")
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda")
    )
    
    # 모델 생성
    print("\n" + "="*60)
    print("Creating Model")
    print("="*60)
    
    model = get_model(
        model_name=args.model,
        num_classes=3,  # 궤양, 암, 용종
        pretrained=args.pretrained
    )
    model.to(device)
    
    print(f"Model: {args.model}")
    print(f"Pretrained: {args.pretrained}")
    print(f"Number of classes: 3")
    
    # Loss & Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    # 학습
    print("\n" + "="*60)
    print("Starting Training")
    print("="*60)
    print()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    best_val_acc = 0.0
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    for epoch in range(1, args.num_epochs + 1):
        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        
        # Validation
        val_loss, val_acc = validate(
            model, val_loader, criterion, device, epoch
        )
        
        # Scheduler step
        scheduler.step(val_loss)
        
        # 결과 출력
        print(f"\n[Epoch {epoch}/{args.num_epochs}]")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss:   {val_loss:.4f}, Val Acc:   {val_acc:.2f}%")
        
        # History 저장
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # Best model 저장
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_path = os.path.join(args.output_dir, "best_model.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
            }, save_path)
            print(f"  💾 Best model saved! (Val Acc: {val_acc:.2f}%)")
        
        # 정기 저장
        if epoch % args.save_interval == 0:
            save_path = os.path.join(args.output_dir, f"model_epoch{epoch}.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_acc': train_acc,
                'val_acc': val_acc,
            }, save_path)
            print(f"  💾 Saved: {save_path}")
        
        print()
    
    # 최종 결과
    print("="*60)
    print("Training Completed!")
    print("="*60)
    print(f"Best Validation Accuracy: {best_val_acc:.2f}%")
    
    # History 저장
    history_path = os.path.join(args.output_dir, "training_history.json")
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"Training history saved to: {history_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Classification Model for Medical Images')
    
    # 데이터 경로
    parser.add_argument('--image-root', type=str,
                    default='/Users/admin/Downloads/datasets/1.Training/1.원천데이터',
                    help='Path to image root directory')
    
    # 데이터셋 설정
    parser.add_argument('--organ', type=str, 
                    choices=['대장', '위'],
                    default='위',
                    help='Organ type (대장 or 위)')
    parser.add_argument('--max-samples', type=int, default=None,
                    help='Maximum samples (default: None = all)')
    parser.add_argument('--val-split', type=float, default=0.2,
                    help='Validation split ratio (default: 0.2)')
    
    # 모델 설정
    parser.add_argument('--model', type=str,
                    choices=['resnet18', 'resnet50', 'efficientnet_b0', 'efficientnet_b1'],
                    default='resnet18',
                    help='Model architecture')
    parser.add_argument('--pretrained', action='store_true', default=True,
                    help='Use ImageNet pretrained weights')
    parser.add_argument('--img-size', type=int, default=224,
                    help='Image size (default: 224)')
    
    # 학습 설정
    parser.add_argument('--batch-size', type=int, default=32,
                    help='Batch size (default: 32)')
    parser.add_argument('--num-epochs', type=int, default=30,
                    help='Number of epochs (default: 30)')
    parser.add_argument('--lr', type=float, default=0.001,
                    help='Learning rate (default: 0.001)')
    parser.add_argument('--weight-decay', type=float, default=1e-4,
                    help='Weight decay (default: 1e-4)')
    
    # 기타
    parser.add_argument('--num-workers', type=int, default=4,
                    help='Number of workers (default: 4)')
    parser.add_argument('--save-interval', type=int, default=10,
                    help='Save model every N epochs (default: 10)')
    parser.add_argument('--output-dir', type=str, 
                    default='outputs/classification',
                    help='Output directory')
    
    args = parser.parse_args()
    
    # 설정 출력
    print("\n" + "="*60)
    print("Training Configuration")
    print("="*60)
    print(f"Model: {args.model}")
    print(f"Organ: {args.organ}")
    print(f"Image size: {args.img_size}")
    print(f"Batch size: {args.batch_size}")
    print(f"Epochs: {args.num_epochs}")
    print(f"Learning rate: {args.lr}")
    print(f"Pretrained: {args.pretrained}")
    print(f"Val split: {args.val_split}")
    print(f"Output: {args.output_dir}")
    print("="*60)
    
    main(args)