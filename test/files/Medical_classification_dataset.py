#!/usr/bin/env python3
"""
의료 영상 Classification Dataset
폴더 구조 기반 간단한 분류 데이터셋
"""

import os
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms


class MedicalClassificationDataset(Dataset):
    """
    의료 영상 분류 Dataset
    
    구조:
    image_root/
    └── 대장/ (또는 위/)
        ├── 궤양/
        │   ├── image1.jpg
        │   └── image2.jpg
        ├── 암/
        └── 용종/
    """
    
    # 클래스 매핑
    CLASS_TO_IDX = {
        '궤양': 0,
        '암': 1,
        '용종': 2
    }
    
    IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}
    
    def __init__(self, image_root, organ_type='위', transform=None, max_samples=None):
        """
        Args:
            image_root: 이미지 루트 디렉토리
            organ_type: '대장' 또는 '위'
            transform: 이미지 변환
            max_samples: 최대 샘플 수 (None이면 전체)
        """
        self.image_root = image_root
        self.organ_type = organ_type
        self.transform = transform
        
        self.samples = []  # (image_path, class_idx)
        
        organ_path = os.path.join(image_root, organ_type)
        
        if not os.path.exists(organ_path):
            raise FileNotFoundError(f"Organ path not found: {organ_path}")
        
        # 각 클래스 폴더에서 이미지 수집
        for class_name, class_idx in self.CLASS_TO_IDX.items():
            class_path = os.path.join(organ_path, class_name)
            
            if not os.path.exists(class_path):
                print(f"⚠️ Warning: Class folder not found: {class_name}")
                continue
            
            # 이미지 파일 수집
            for img_name in os.listdir(class_path):
                if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    continue
                
                img_path = os.path.join(class_path, img_name)
                self.samples.append((img_path, class_idx))
        
        # 샘플 수 제한
        if max_samples is not None and len(self.samples) > max_samples:
            import random
            random.seed(42)
            random.shuffle(self.samples)
            self.samples = self.samples[:max_samples]
        
        # 통계 출력
        from collections import Counter
        class_counts = Counter(class_idx for _, class_idx in self.samples)
        
        print(f"\n📊 {organ_type} Classification Dataset:")
        print(f"   Total samples: {len(self.samples)}")
        for class_idx, count in sorted(class_counts.items()):
            class_name = self.IDX_TO_CLASS[class_idx]
            print(f"   {class_name}: {count} samples")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, class_idx = self.samples[idx]
        
        # 이미지 로드
        image = Image.open(img_path).convert('RGB')
        
        # 변환 적용
        if self.transform:
            image = self.transform(image)
        
        return image, class_idx


def get_transforms(img_size=224, is_training=True):
    """
    이미지 변환 정의
    
    Args:
        img_size: 이미지 크기
        is_training: 학습용이면 augmentation 적용
    """
    if is_training:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])


if __name__ == "__main__":
    # 테스트
    dataset = MedicalClassificationDataset(
        image_root='/Users/admin/Downloads/datasets/1.Training/1.원천데이터',
        organ_type='위',
        transform=get_transforms(img_size=224, is_training=True),
        max_samples=100
    )
    
    print(f"\nDataset size: {len(dataset)}")
    
    # 첫 샘플 확인
    image, label = dataset[0]
    print(f"Image shape: {image.shape}")
    print(f"Label: {label} ({dataset.IDX_TO_CLASS[label]})")