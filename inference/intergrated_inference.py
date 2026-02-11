#!/usr/bin/env python3
"""
의료 영상 통합 추론 시스템
Classification + Segmentation
"""

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import matplotlib.pyplot as plt
import cv2
from pathlib import Path
from typing import Union, Dict, Tuple
import time


class IntegratedMedicalClassifier:
    """Classification + Segmentation 통합 분류기"""
    
    CLASS_NAMES = {
        0: '궤양',
        1: '암',
        2: '용종'
    }
    
    CLASS_COLORS = {
        0: (255, 255, 0),   # 궤양: 노란색
        1: (255, 0, 0),     # 암: 빨간색
        2: (0, 255, 0)      # 용종: 초록색
    }
    
    def __init__(self,
                classification_checkpoint: str,
                segmentation_checkpoint: str,
                organ: str = '위',
                device: str = 'auto'):
        """
        Args:
            classification_checkpoint: Classification 모델 경로
            segmentation_checkpoint: Segmentation 모델 경로
            organ: '대장' or '위'
            device: 'auto', 'cuda', 'mps', 'cpu'
        """
        self.organ = organ
        
        # Device 설정
        if device == 'auto':
            if torch.cuda.is_available():
                self.device = torch.device('cuda')
            elif torch.backends.mps.is_available():
                self.device = torch.device('mps')
            else:
                self.device = torch.device('cpu')
        else:
            self.device = torch.device(device)
        
        print(f"🖥️ Using {self.device}")
        
        # Classification 모델 로드
        print("📦 Loading Classification model...")
        self.cls_model = self._load_classification_model(classification_checkpoint)
        
        # Segmentation 모델 로드
        print("📦 Loading Segmentation model...")
        self.seg_model = self._load_segmentation_model(segmentation_checkpoint)
        
        # Transform 정의
        self.cls_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        self.seg_transform = transforms.ToTensor()
        
        print("✅ Models loaded successfully!\n")
    
    def _load_classification_model(self, checkpoint_path):
        """Classification 모델 로드"""
        from torchvision.models import resnet18
        
        model = resnet18(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, 3)
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()
        
        return model
    
    def _load_segmentation_model(self, checkpoint_path):
        """Segmentation 모델 로드"""
        from torchvision.models.detection import maskrcnn_resnet50_fpn
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
        from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
        
        model = maskrcnn_resnet50_fpn(weights=None)
        
        # Box predictor
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 4)
        
        # Mask predictor
        in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
        model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, 4)
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()
        
        return model
    
    def predict(self, 
                image: Union[str, Path, Image.Image],
                score_threshold: float = 0.5) -> Dict:
        """
        통합 예측 (Classification + Segmentation)
        
        Args:
            image: 이미지 경로 또는 PIL Image
            score_threshold: Segmentation threshold
            
        Returns:
            dict: 통합 결과
        """
        start_time = time.time()
        
        # 이미지 로드
        if isinstance(image, (str, Path)):
            pil_image = Image.open(image).convert('RGB')
        else:
            pil_image = image.convert('RGB')
        
        original_size = pil_image.size
        
        # 1. Classification 예측
        cls_result = self._predict_classification(pil_image)
        
        # 2. Segmentation 예측
        seg_result = self._predict_segmentation(pil_image, score_threshold)
        
        total_time = time.time() - start_time
        
        return {
            'classification': cls_result,
            'segmentation': seg_result,
            'total_inference_time_ms': total_time * 1000,
            'original_image': pil_image
        }
    
    def _predict_classification(self, image: Image.Image) -> Dict:
        """Classification 예측"""
        img_tensor = self.cls_transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = self.cls_model(img_tensor)
            probabilities = F.softmax(outputs, dim=1)
        
        probs = probabilities[0].cpu().numpy()
        predicted_idx = int(np.argmax(probs))
        
        return {
            'predicted_class': self.CLASS_NAMES[predicted_idx],
            'predicted_class_idx': predicted_idx,
            'confidence': float(probs[predicted_idx]),
            'class_probabilities': {
                self.CLASS_NAMES[i]: float(probs[i])
                for i in range(3)
            }
        }
    
    def _predict_segmentation(self, image: Image.Image, threshold: float) -> Dict:
        """Segmentation 예측"""
        # 384x384로 리사이즈 (학습 시 크기)
        resized_image = image.resize((384, 384), Image.BILINEAR)
        img_tensor = self.seg_transform(resized_image).to(self.device)
        
        with torch.no_grad():
            predictions = self.seg_model([img_tensor])[0]
        
        # Threshold 적용
        keep = predictions['scores'] > threshold
        
        boxes = predictions['boxes'][keep].cpu().numpy()
        scores = predictions['scores'][keep].cpu().numpy()
        labels = predictions['labels'][keep].cpu().numpy()
        masks = predictions['masks'][keep].cpu().numpy()
        
        # 원본 크기로 스케일 조정
        scale_x = image.size[0] / 384
        scale_y = image.size[1] / 384
        
        scaled_boxes = boxes.copy()
        if len(boxes) > 0:
            scaled_boxes[:, [0, 2]] *= scale_x
            scaled_boxes[:, [1, 3]] *= scale_y
        
        return {
            'num_detections': len(boxes),
            'boxes': scaled_boxes.tolist() if len(boxes) > 0 else [],
            'scores': scores.tolist() if len(scores) > 0 else [],
            'labels': labels.tolist() if len(labels) > 0 else [],
            'masks': masks,
            'original_size': image.size
        }
    
    def visualize_results(self, 
                        result: Dict,
                        save_path: str = None) -> Image.Image:
        """
        결과 시각화 (원본 + 마스크 + 박스)
        
        Returns:
            PIL.Image: 시각화된 이미지
        """
        image = result['original_image'].copy()
        seg_result = result['segmentation']
        cls_result = result['classification']
        
        # NumPy로 변환
        img_array = np.array(image)
        
        # 마스크 오버레이
        if seg_result['num_detections'] > 0:
            masks = seg_result['masks']
            labels = seg_result['labels']
            boxes = seg_result['boxes']
            scores = seg_result['scores']
            
            # 통합 마스크 생성
            overlay = img_array.copy()
            
            for i, (mask, label, box, score) in enumerate(zip(masks, labels, boxes, scores)):
                # 마스크 리사이즈
                mask_resized = cv2.resize(
                    mask[0],
                    (image.size[0], image.size[1]),
                    interpolation=cv2.INTER_NEAREST
                )
                
                # 색상 적용
                color = self.CLASS_COLORS.get(label - 1, (255, 255, 255))
                mask_binary = (mask_resized > 0.5).astype(np.uint8)
                
                # 마스크 오버레이
                for c in range(3):
                    overlay[:, :, c] = np.where(
                        mask_binary == 1,
                        overlay[:, :, c] * 0.5 + color[c] * 0.5,
                        overlay[:, :, c]
                    )
            
            # 마스크 적용
            img_array = overlay.astype(np.uint8)
            
            # 바운딩 박스 그리기
            img_pil = Image.fromarray(img_array)
            draw = ImageDraw.Draw(img_pil)
            
            try:
                font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20)
            except:
                font = ImageFont.load_default()
            
            for label, box, score in zip(labels, boxes, scores):
                x1, y1, x2, y2 = box
                color = self.CLASS_COLORS.get(label - 1, (255, 255, 255))
                
                # 박스
                draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
                
                # 레이블
                class_name = self.CLASS_NAMES.get(label - 1, 'unknown')
                text = f"{class_name} {score:.2f}"
                
                # 텍스트 배경
                text_bbox = draw.textbbox((x1, y1 - 25), text, font=font)
                draw.rectangle(text_bbox, fill=color)
                draw.text((x1, y1 - 25), text, fill='white', font=font)
            
            img_array = np.array(img_pil)
        
        # 상단에 Classification 결과 추가
        result_image = Image.fromarray(img_array)
        
        # 최종 이미지 생성
        final_image = Image.new('RGB', (result_image.size[0], result_image.size[1] + 60), 'white')
        final_image.paste(result_image, (0, 60))
        
        draw = ImageDraw.Draw(final_image)
        try:
            font_large = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24)
        except:
            font_large = ImageFont.load_default()
        
        # Classification 결과 텍스트
        cls_text = f"진단: {cls_result['predicted_class']} ({cls_result['confidence']:.1%})"
        draw.text((10, 10), cls_text, fill='black', font=font_large)
        
        seg_text = f"병변 {seg_result['num_detections']}개 감지"
        draw.text((10, 35), seg_text, fill='gray', font=font_large)
        
        if save_path:
            final_image.save(save_path)
            print(f"📊 Visualization saved to: {save_path}")
        
        return final_image


def main():
    """CLI 테스트"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Integrated Medical Image Analysis')
    parser.add_argument('--image', type=str, required=True)
    parser.add_argument('--organ', type=str, choices=['대장', '위'], default='위')
    parser.add_argument('--cls-checkpoint', type=str, required=True)
    parser.add_argument('--seg-checkpoint', type=str, required=True)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--output', type=str, default='result.png')
    
    args = parser.parse_args()
    
    # 통합 분류기 초기화
    classifier = IntegratedMedicalClassifier(
        classification_checkpoint=args.cls_checkpoint,
        segmentation_checkpoint=args.seg_checkpoint,
        organ=args.organ
    )
    
    # 예측
    result = classifier.predict(args.image, score_threshold=args.threshold)
    
    # 결과 출력
    print("="*60)
    print("📊 PREDICTION RESULTS")
    print("="*60)
    print(f"\n🎯 Classification:")
    print(f"   Predicted: {result['classification']['predicted_class']}")
    print(f"   Confidence: {result['classification']['confidence']:.2%}")
    
    print(f"\n🔍 Segmentation:")
    print(f"   Detections: {result['segmentation']['num_detections']}")
    
    print(f"\n⏱️  Total Time: {result['total_inference_time_ms']:.1f}ms")
    print("="*60 + "\n")
    
    # 시각화
    vis_image = classifier.visualize_results(result, save_path=args.output)
    
    print(f"✅ Results saved to: {args.output}")


if __name__ == "__main__":
    main()