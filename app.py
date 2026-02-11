#!/usr/bin/env python3
"""
의료 영상 Classification 웹 데모 (Gradio)
실무용 - 깔끔한 UI, 상세한 결과 표시
"""

import gradio as gr
import torch
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
from datetime import datetime

from final_inference import MedicalImageClassifier


class MedicalDemoApp:
    """의료 영상 분류 웹 데모 애플리케이션"""
    
    def __init__(self):
        """모델 초기화"""
        self.classifiers = {}
        self.current_organ = None
        
        # 모델 경로 설정
        self.model_paths = {
            '대장': {
                'checkpoint': '/Users/admin/Downloads/medical_segmentation/outputs/classification_대장_resnet18_full/best_model.pth',
                'accuracy': '91.11%',
                'description': '궤양 99.3%, 암 96.7%, 용종 77.3%'
            },
            '위': {
                'checkpoint': '/Users/admin/Downloads/medical_segmentation/outputs/classification_위_resnet18_full/best_model.pth',
                'accuracy': '96.89%',
                'description': '궤양 97.3%, 암 94.7%, 용종 98.7%'
            }
        }
        
        print("🚀 Initializing Medical Image Classifier Demo...")
    
    def load_classifier(self, organ: str):
        """분류기 로드 (캐싱)"""
        if organ not in self.classifiers:
            print(f"📦 Loading {organ} model...")
            
            self.classifiers[organ] = MedicalImageClassifier(
                checkpoint_path=self.model_paths[organ]['checkpoint'],
                model_name='resnet18',
                device='auto'
            )
            
            print(f"✅ {organ} model loaded successfully!")
        
        self.current_organ = organ
        return self.classifiers[organ]
    
    def create_probability_chart(self, probabilities: dict) -> plt.Figure:
        """확률 막대 그래프 생성"""
        fig, ax = plt.subplots(figsize=(8, 4))
        
        classes = list(probabilities.keys())
        probs = list(probabilities.values())
        
        # 최대값 클래스 강조
        colors = ['#FF6B6B' if p == max(probs) else '#4ECDC4' for p in probs]
        
        bars = ax.barh(classes, probs, color=colors, alpha=0.8)
        
        # 스타일링
        ax.set_xlabel('확률 (Probability)', fontsize=12, weight='bold')
        ax.set_title('클래스별 예측 확률', fontsize=13, weight='bold', pad=15)
        ax.set_xlim(0, 1)
        ax.grid(axis='x', alpha=0.3, linestyle='--')
        
        # 한글 폰트 설정
        try:
            plt.rcParams['font.family'] = 'AppleGothic'
            plt.rcParams['axes.unicode_minus'] = False
        except:
            pass
        
        # 확률 값 표시
        for bar, prob in zip(bars, probs):
            width = bar.get_width()
            ax.text(width + 0.02, bar.get_y() + bar.get_height()/2,
                f'{prob:.1%}',
                va='center', fontsize=11, weight='bold')
        
        plt.tight_layout()
        return fig
    
    def predict_image(self, image: np.ndarray, organ: str) -> tuple:
        """
        이미지 예측 및 결과 반환
        
        Returns:
            (result_text, probability_chart, detailed_json)
        """
        if image is None:
            return "⚠️ 이미지를 업로드해주세요.", None, ""
        
        try:
            # 분류기 로드
            classifier = self.load_classifier(organ)
            
            # PIL Image로 변환
            pil_image = Image.fromarray(image)
            
            # 예측
            result = classifier.predict(
                pil_image,
                return_probs=True,
                top_k=3
            )
            
            # 결과 텍스트 생성
            result_text = self._format_result_text(result, organ)
            
            # 확률 차트 생성
            prob_chart = self.create_probability_chart(result['class_probabilities'])
            
            # 상세 JSON
            detailed_json = json.dumps(result, indent=2, ensure_ascii=False)
            
            return result_text, prob_chart, detailed_json
            
        except Exception as e:
            error_msg = f"❌ 오류 발생: {str(e)}"
            return error_msg, None, str(e)
    
    def _format_result_text(self, result: dict, organ: str) -> str:
        """결과를 보기 좋게 포맷팅"""
        predicted_class = result['predicted_class']
        confidence = result['confidence']
        
        # 신뢰도에 따른 아이콘
        if confidence >= 0.9:
            confidence_icon = "🟢"
            confidence_level = "매우 높음"
        elif confidence >= 0.7:
            confidence_icon = "🟡"
            confidence_level = "높음"
        elif confidence >= 0.5:
            confidence_icon = "🟠"
            confidence_level = "보통"
        else:
            confidence_icon = "🔴"
            confidence_level = "낮음"
        
        # 메인 결과
        text = f"""
# 🏥 진단 결과

---

## 📋 기본 정보
- **검사 부위**: {organ}
- **검사 시간**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- **추론 시간**: {result['inference_time_ms']:.1f}ms

---

## 🎯 예측 결과

### {confidence_icon} 예측: **{predicted_class}** ({result['predicted_class_en']})
- **신뢰도**: {confidence:.2%} ({confidence_level})

---

## 📊 상위 3개 예측

"""
        
        # Top-3 결과
        for i, pred in enumerate(result['top_k_predictions'], 1):
            bar = "█" * int(pred['probability'] * 20)
            text += f"{i}. **{pred['class']}**: {pred['probability']:.1%} {bar}\n"
        
        text += "\n---\n\n"
        
        # 권장 사항
        if confidence >= 0.9:
            text += "### ✅ 권장 사항\n"
            text += "신뢰도가 매우 높습니다. 전문의 확인을 권장합니다.\n"
        elif confidence >= 0.7:
            text += "### ⚠️ 권장 사항\n"
            text += "신뢰도가 높습니다. 정확한 진단을 위해 추가 검사를 권장합니다.\n"
        else:
            text += "### ⚠️ 주의 사항\n"
            text += "신뢰도가 낮습니다. 반드시 전문의 진단을 받으시기 바랍니다.\n"
        
        text += "\n---\n\n"
        text += "**⚠️ 면책 조항**: 본 AI 진단은 참고용이며, 최종 진단은 반드시 의료 전문가와 상담하시기 바랍니다."
        
        return text
    
    def create_demo(self):
        """Gradio 데모 생성"""
        
        # 커스텀 CSS
        custom_css = """
        .gradio-container {
            font-family: 'Arial', sans-serif;
        }
        .output-markdown h1 {
            color: #2C3E50;
            border-bottom: 3px solid #3498DB;
            padding-bottom: 10px;
        }
        .output-markdown h2 {
            color: #34495E;
            margin-top: 20px;
        }
        """
        
        # Gradio 인터페이스
        with gr.Blocks(css=custom_css, title="의료 영상 AI 진단") as demo:
            
            gr.Markdown("""
            # 🏥 의료 영상 AI 진단 시스템
            
            **대장/위 내시경 이미지 자동 분류 시스템**
            
            ResNet18 기반 딥러닝 모델로 궤양, 암, 용종을 자동으로 분류합니다.
            
            ---
            """)
            
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 📤 입력")
                    
                    # 장기 선택
                    organ_selector = gr.Radio(
                        choices=['대장', '위'],
                        value='위',
                        label="검사 부위 선택",
                        info="분석할 장기를 선택하세요"
                    )
                    
                    # 모델 정보 표시
                    model_info = gr.Markdown(
                        f"""
                        **모델 정보 (위)**
                        - 정확도: {self.model_paths['위']['accuracy']}
                        - 성능: {self.model_paths['위']['description']}
                        """
                    )
                    
                    # 이미지 업로드
                    image_input = gr.Image(
                        label="내시경 이미지 업로드",
                        type="numpy",
                        height=300
                    )
                    
                    # 예측 버튼
                    predict_btn = gr.Button(
                        "🔍 진단 시작",
                        variant="primary",
                        size="lg"
                    )
                    
                    # 예제 이미지
                    gr.Markdown("### 📁 예제 이미지")
                    gr.Examples(
                        examples=[],  # 실제 예제 이미지 경로 추가 가능
                        inputs=image_input,
                        label="샘플 이미지 (준비 중)"
                    )
                
                with gr.Column(scale=2):
                    gr.Markdown("### 📊 결과")
                    
                    # 결과 탭
                    with gr.Tabs():
                        with gr.Tab("요약"):
                            result_output = gr.Markdown()
                        
                        with gr.Tab("확률 분포"):
                            prob_chart = gr.Plot(label="클래스별 확률")
                        
                        with gr.Tab("상세 정보"):
                            json_output = gr.Code(
                                language="json",
                                label="Raw JSON Output"
                            )
            
            # 장기 변경 시 모델 정보 업데이트
            def update_model_info(organ):
                return f"""
                **모델 정보 ({organ})**
                - 정확도: {self.model_paths[organ]['accuracy']}
                - 성능: {self.model_paths[organ]['description']}
                """
            
            organ_selector.change(
                fn=update_model_info,
                inputs=organ_selector,
                outputs=model_info
            )
            
            # 예측 버튼 클릭
            predict_btn.click(
                fn=self.predict_image,
                inputs=[image_input, organ_selector],
                outputs=[result_output, prob_chart, json_output]
            )
            
            # 푸터
            gr.Markdown("""
            ---
            
            ### ℹ️ 사용 방법
            1. 검사 부위 (대장/위) 선택
            2. 내시경 이미지 업로드
            3. "진단 시작" 버튼 클릭
            4. 결과 확인 (요약/확률 분포/상세 정보)
            
            ### ⚠️ 주의사항
            - 본 시스템은 보조 진단 도구이며, 최종 진단은 의료 전문가가 수행해야 합니다.
            - 높은 신뢰도의 결과도 반드시 전문의 확인이 필요합니다.
            
            ### 📈 모델 성능
            - **위 모델**: 96.89% 정확도 (궤양 97.3%, 암 94.7%, 용종 98.7%)
            - **대장 모델**: 91.11% 정확도 (궤양 99.3%, 암 96.7%, 용종 77.3%)
            
            ---
            
            **Powered by ResNet18 | Developed with PyTorch & Gradio**
            """)
        
        return demo


def main():
    """메인 실행 함수"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Medical Image Classification Web Demo')
    parser.add_argument('--share', action='store_true',
                    help='Create public link (for sharing)')
    parser.add_argument('--port', type=int, default=7860,
                    help='Port number (default: 7860)')
    parser.add_argument('--server-name', type=str, default='127.0.0.1',
                    help='Server name (default: 127.0.0.1)')
    
    args = parser.parse_args()
    
    # 앱 생성
    app = MedicalDemoApp()
    demo = app.create_demo()
    
    # 실행
    print("\n" + "="*60)
    print("🚀 Starting Web Demo...")
    print("="*60)
    print(f"📍 Local URL: http://{args.server_name}:{args.port}")
    if args.share:
        print("🌐 Public URL will be generated...")
    print("="*60 + "\n")
    
    demo.launch(
        server_name=args.server_name,
        server_port=args.port,
        share=args.share,
        show_error=True
    )


if __name__ == "__main__":
    main()