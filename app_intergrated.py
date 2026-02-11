#!/usr/bin/env python3
"""
의료 영상 통합 웹 데모 (Gradio)
Classification + Segmentation
"""

import gradio as gr
import numpy as np
from PIL import Image
from datetime import datetime
import json

from inference.intergrated_inference import IntegratedMedicalClassifier


class IntegratedMedicalDemoApp:
    """통합 의료 영상 분석 웹 데모"""
    
    def __init__(self):
        self.classifiers = {}
        
        # 모델 경로 설정
        self.model_paths = {
            '대장': {
                'classification': '/Users/admin/Downloads/medical_segmentation/outputs/classification_대장_resnet18_full/best_model.pth',
                'segmentation': '/Users/admin/Downloads/medical_segmentation/outputs/colon_seg/model_epoch10.pth',
                'accuracy': 'Classification 91.11%, Segmentation F1 60%'
            },
            '위': {
                'classification': '/Users/admin/Downloads/medical_segmentation/outputs/classification_위_resnet18_full/best_model.pth',
                'segmentation': '/Users/admin/Downloads/medical_segmentation/outputs/stomach_seg/model_epoch10.pth',
                'accuracy': 'Classification 96.89%'
            }
        }
        
        print("🚀 Initializing Integrated Medical Classifier Demo...")
    
    def load_classifier(self, organ: str):
        """분류기 로드 (캐싱)"""
        if organ not in self.classifiers:
            print(f"📦 Loading {organ} models...")
            
            self.classifiers[organ] = IntegratedMedicalClassifier(
                classification_checkpoint=self.model_paths[organ]['classification'],
                segmentation_checkpoint=self.model_paths[organ]['segmentation'],
                organ=organ,
                device='auto'
            )
            
            print(f"✅ {organ} models loaded!")
        
        return self.classifiers[organ]
    
    def predict_and_visualize(self,
                            image: np.ndarray,
                            organ: str,
                            threshold: float) -> tuple:
        """
        예측 및 시각화
        
        Returns:
            (result_text, visualization_image, detailed_json)
        """
        if image is None:
            return "⚠️ 이미지를 업로드해주세요.", None, ""
        
        try:
            # 분류기 로드
            classifier = self.load_classifier(organ)
            
            # PIL Image로 변환
            pil_image = Image.fromarray(image)
            
            # 통합 예측
            result = classifier.predict(pil_image, score_threshold=threshold)
            
            # 시각화
            vis_image = classifier.visualize_results(result)
            
            # 결과 텍스트
            result_text = self._format_result_text(result, organ)
            
            # JSON
            detailed_json = json.dumps({
                'classification': result['classification'],
                'segmentation': {
                    'num_detections': result['segmentation']['num_detections'],
                    'detections': [
                        {
                            'class': classifier.CLASS_NAMES.get(int(label) - 1, 'unknown'),
                            'score': float(score),
                            'box': box
                        }
                        for label, score, box in zip(
                            result['segmentation']['labels'],
                            result['segmentation']['scores'],
                            result['segmentation']['boxes']
                        )
                    ]
                },
                'total_time_ms': result['total_inference_time_ms']
            }, indent=2, ensure_ascii=False)
            
            return result_text, vis_image, detailed_json
            
        except Exception as e:
            import traceback
            error_msg = f"❌ 오류 발생: {str(e)}\n\n{traceback.format_exc()}"
            return error_msg, None, str(e)
    
    def _format_result_text(self, result: dict, organ: str) -> str:
        """결과 포맷팅"""
        cls_result = result['classification']
        seg_result = result['segmentation']
        
        predicted_class = cls_result['predicted_class']
        confidence = cls_result['confidence']
        num_detections = seg_result['num_detections']
        
        # 신뢰도 레벨
        if confidence >= 0.9:
            confidence_icon = "🟢"
            confidence_level = "매우 높음"
        elif confidence >= 0.7:
            confidence_icon = "🟡"
            confidence_level = "높음"
        else:
            confidence_icon = "🟠"
            confidence_level = "보통"
        
        text = f"""
# 🏥 통합 진단 결과

---

## 📋 기본 정보
- **검사 부위**: {organ}
- **검사 시간**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- **총 처리 시간**: {result['total_inference_time_ms']:.1f}ms

---

## 🎯 Classification 결과

### {confidence_icon} 예측: **{predicted_class}**
- **신뢰도**: {confidence:.2%} ({confidence_level})

### 📊 클래스별 확률
"""
        
        for cls, prob in cls_result['class_probabilities'].items():
            bar = "█" * int(prob * 20)
            text += f"- **{cls}**: {prob:.1%} {bar}\n"
        
        text += "\n---\n\n"
        
        # Segmentation 결과
        text += f"""
## 🔍 Segmentation 결과

- **감지된 병변 수**: {num_detections}개
"""
        
        if num_detections > 0:
            text += "\n### 감지된 병변 상세:\n\n"
            
            from inference.intergrated_inference import IntegratedMedicalClassifier
            class_names = IntegratedMedicalClassifier.CLASS_NAMES
            
            for i, (label, score, box) in enumerate(zip(
                seg_result['labels'],
                seg_result['scores'],
                seg_result['boxes']
            ), 1):
                class_name = class_names.get(label - 1, 'unknown')
                text += f"{i}. **{class_name}** (신뢰도: {score:.1%})\n"
                text += f"   위치: [{box[0]:.0f}, {box[1]:.0f}] - [{box[2]:.0f}, {box[3]:.0f}]\n\n"
        else:
            text += "\n⚠️ 병변이 감지되지 않았습니다. (Threshold를 낮춰보세요)\n"
        
        text += "\n---\n\n"
        
        # 권장 사항
        if confidence >= 0.9 and num_detections > 0:
            text += "### ✅ 권장 사항\n"
            text += f"신뢰도가 매우 높으며 {num_detections}개의 병변이 감지되었습니다.\n"
            text += "즉시 전문의 진료를 권장합니다.\n"
        elif num_detections > 0:
            text += "### ⚠️ 주의 사항\n"
            text += f"{num_detections}개의 병변이 감지되었습니다.\n"
            text += "정확한 진단을 위해 전문의 상담이 필요합니다.\n"
        else:
            text += "### ℹ️ 안내\n"
            text += "병변이 감지되지 않았으나, 최종 판단은 전문의와 상담하시기 바랍니다.\n"
        
        text += "\n---\n\n"
        text += "**⚠️ 면책 조항**: 본 AI 진단은 참고용이며, 최종 진단은 반드시 의료 전문가와 상담하시기 바랍니다."
        
        return text
    
    def create_demo(self):
        """Gradio 데모 생성"""
        
        custom_css = """
        .gradio-container {
            font-family: 'Arial', sans-serif;
        }
        """
        
        with gr.Blocks(css=custom_css, title="의료 영상 AI 통합 진단") as demo:
            
            gr.Markdown("""
            # 🏥 의료 영상 AI 통합 진단 시스템
            
            **Classification + Segmentation 통합 분석**
            
            - **Classification**: 질병 종류 자동 분류 (궤양/암/용종)
            - **Segmentation**: 병변 위치 정확 표시 (바운딩 박스 + 마스크)
            
            ---
            """)
            
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 📤 입력")
                    
                    organ_selector = gr.Radio(
                        choices=['대장', '위'],
                        value='위',
                        label="검사 부위",
                        info="분석할 장기 선택"
                    )
                    
                    model_info = gr.Markdown(
                        f"**모델 정보 (위)**\n{self.model_paths['위']['accuracy']}"
                    )
                    
                    image_input = gr.Image(
                        label="내시경 이미지",
                        type="numpy",
                        height=300
                    )
                    
                    threshold_slider = gr.Slider(
                        minimum=0.1,
                        maximum=0.9,
                        value=0.5,
                        step=0.1,
                        label="Detection Threshold",
                        info="낮을수록 더 많이 감지 (민감도)"
                    )
                    
                    predict_btn = gr.Button(
                        "🔍 통합 진단 시작",
                        variant="primary",
                        size="lg"
                    )
                
                with gr.Column(scale=2):
                    gr.Markdown("### 📊 결과")
                    
                    with gr.Tabs():
                        with gr.Tab("시각화"):
                            vis_output = gr.Image(
                                label="병변 위치 표시",
                                type="pil"
                            )
                        
                        with gr.Tab("상세 결과"):
                            result_output = gr.Markdown()
                        
                        with gr.Tab("Raw JSON"):
                            json_output = gr.Code(
                                language="json",
                                label="JSON Output"
                            )
            
            # 장기 변경 시
            def update_model_info(organ):
                return f"**모델 정보 ({organ})**\n{self.model_paths[organ]['accuracy']}"
            
            organ_selector.change(
                fn=update_model_info,
                inputs=organ_selector,
                outputs=model_info
            )
            
            # 예측 버튼
            predict_btn.click(
                fn=self.predict_and_visualize,
                inputs=[image_input, organ_selector, threshold_slider],
                outputs=[result_output, vis_output, json_output]
            )
            
            gr.Markdown("""
            ---
            
            ### 🎨 색상 가이드
            - 🟡 **노란색**: 궤양
            - 🔴 **빨간색**: 암
            - 🟢 **초록색**: 용종
            
            ### 💡 사용 팁
            - Threshold 조정: 병변이 안 보이면 낮추기, 너무 많으면 높이기
            - 처리 시간: Classification (~30ms) + Segmentation (~2000ms)
            
            ### ⚠️ 주의사항
            - 본 시스템은 보조 진단 도구입니다
            - 최종 진단은 반드시 의료 전문가가 수행해야 합니다
            
            ---
            
            **Powered by ResNet18 (Classification) + Mask R-CNN (Segmentation)**
            """)
        
        return demo


def main():
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--share', action='store_true')
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--server-name', type=str, default='127.0.0.1')
    
    args = parser.parse_args()
    
    app = IntegratedMedicalDemoApp()
    demo = app.create_demo()
    
    print("\n" + "="*60)
    print("🚀 Starting Integrated Medical Analysis Demo...")
    print("="*60)
    print(f"📍 URL: http://{args.server_name}:{args.port}")
    print("="*60 + "\n")
    
    demo.launch(
        server_name=args.server_name,
        server_port=args.port,
        share=args.share
    )


if __name__ == "__main__":
    main()