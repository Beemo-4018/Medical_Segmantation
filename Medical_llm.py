#!/usr/bin/env python3
"""
진료 기록 요약 시스템 (LLM 기반)
GPT를 사용한 의료 대화 자동 요약
"""

import pandas as pd
import numpy as np
from openai import OpenAI
import json
import time
from pathlib import Path
from typing import List, Dict
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os


class MedicalConversationSummarizer:
    """진료 대화 요약 시스템"""
    
    def __init__(self, api_key: str = None, model: str = "gpt-4o-mini"):
        """
        Args:
            api_key: OpenAI API 키
            model: 사용할 모델 ('gpt-4', 'gpt-4o-mini', 'gpt-3.5-turbo')
        """
        self.model = model
        
        if api_key:
            self.client = OpenAI(api_key=api_key)
        else:
            # 환경변수에서 자동으로 가져옴
            self.client = OpenAI()
        
        print(f"✅ OpenAI Client initialized with model: {model}")
    
    def load_conversations(self, file_path: str) -> pd.DataFrame:
        """
        진료 대화 데이터 로드
        
        Args:
            file_path: Excel 파일 경로
            
        Returns:
            DataFrame: 로드된 데이터
        """
        print(f"\n📂 Loading data from: {file_path}")
        
        df = pd.read_excel(file_path)
        
        print(f"✅ Loaded {len(df)} conversation turns")
        print(f"   Unique conversations: {df['id'].nunique()}")
        
        return df
    
    def format_conversation(self, conversation_df: pd.DataFrame) -> str:
        """
        대화를 텍스트로 포맷팅
        
        Args:
            conversation_df: 하나의 대화 ID에 해당하는 DataFrame
            
        Returns:
            str: 포맷팅된 대화 텍스트
        """
        conversation_text = []
        
        for _, row in conversation_df.iterrows():
            speaker = "환자" if row['from'] == 'client' else "의사"
            text = row['text']
            conversation_text.append(f"{speaker}: {text}")
        
        return "\n".join(conversation_text)
    
    def create_summary_prompt(self, conversation: str) -> str:
        """
        요약을 위한 프롬프트 생성
        
        Args:
            conversation: 포맷팅된 대화 텍스트
            
        Returns:
            str: LLM 프롬프트
        """
        prompt = f"""다음은 환자와 의사 간의 진료 대화 내용입니다. 
이 대화를 의료 전문가가 검토할 수 있도록 체계적으로 요약해주세요.

# 대화 내용:
{conversation}

# 요약 형식:
다음 항목들을 포함하여 요약해주세요:

1. 주호소 (Chief Complaint): 환자가 호소하는 주요 증상
2. 현병력 (Present Illness): 증상의 발생 시기, 경과, 특징
3. 진찰 및 검사 소견 (Examination Findings): 의사가 언급한 진찰 또는 검사 결과
4. 진단 (Diagnosis): 추정되는 진단명 (언급된 경우)
5. 치료 계획 (Treatment Plan): 처방된 약물, 생활습관 개선, 추가 검사 등
6. 주요 권고사항 (Key Recommendations): 환자에게 제공된 주요 조언

각 항목을 간결하고 명확하게 작성하되, 의학적으로 중요한 정보는 누락하지 마세요.
"""
        return prompt
    
    def summarize_conversation(self, 
                            conversation: str,
                            temperature: float = 0.3,
                            max_tokens: int = 1000) -> Dict:
        """
        단일 대화 요약
        
        Args:
            conversation: 대화 텍스트
            temperature: 창의성 조절 (0~1, 낮을수록 일관적)
            max_tokens: 최대 토큰 수
            
        Returns:
            dict: 요약 결과
        """
        prompt = self.create_summary_prompt(conversation)
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "당신은 의료 전문가를 위한 진료 기록 요약 전문가입니다. "
                                "대화 내용을 체계적이고 간결하게 요약하여 "
                                "의료진이 빠르게 핵심 정보를 파악할 수 있도록 도와주세요."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            summary = response.choices[0].message.content
            tokens_used = response.usage.total_tokens
            
            return {
                'summary': summary,
                'tokens_used': tokens_used,
                'model': self.model,
                'success': True,
                'error': None
            }
            
        except Exception as e:
            return {
                'summary': None,
                'tokens_used': 0,
                'model': self.model,
                'success': False,
                'error': str(e)
            }
    
    def batch_summarize(self,
                    df: pd.DataFrame,
                    max_conversations: int = None,
                    delay: float = 1.0,
                    save_path: str = None) -> pd.DataFrame:
        """
        전체 대화 배치 요약
        
        Args:
            df: 대화 데이터 DataFrame
            max_conversations: 처리할 최대 대화 수 (None = 전체)
            delay: API 호출 간 대기 시간 (초)
            save_path: 중간 결과 저장 경로
            
        Returns:
            DataFrame: 요약 결과
        """
        print("\n" + "="*60)
        print("📝 Starting Batch Summarization")
        print("="*60)
        
        conversation_ids = df['id'].unique()
        
        if max_conversations:
            conversation_ids = conversation_ids[:max_conversations]
            print(f"⚠️ Limiting to {max_conversations} conversations")
        
        print(f"📊 Total conversations to process: {len(conversation_ids)}")
        print(f"⏱️ Estimated time: ~{len(conversation_ids) * delay / 60:.1f} minutes")
        print()
        
        results = []
        total_tokens = 0
        
        for conv_id in tqdm(conversation_ids, desc="Summarizing"):
            # 해당 대화 추출
            conv_df = df[df['id'] == conv_id].sort_values('turn_index')
            
            # 대화 포맷팅
            conversation_text = self.format_conversation(conv_df)
            
            # 요약
            result = self.summarize_conversation(conversation_text)
            
            # 결과 저장
            results.append({
                'conversation_id': conv_id,
                'num_turns': len(conv_df),
                'original_length': len(conversation_text),
                'summary': result['summary'],
                'summary_length': len(result['summary']) if result['summary'] else 0,
                'tokens_used': result['tokens_used'],
                'success': result['success'],
                'error': result['error'],
                'model': result['model']
            })
            
            total_tokens += result['tokens_used']
            
            # Rate limiting
            time.sleep(delay)
            
            # 중간 저장 (10개마다)
            if save_path and len(results) % 10 == 0:
                temp_df = pd.DataFrame(results)
                temp_df.to_csv(save_path.replace('.csv', '_temp.csv'), 
                            index=False, encoding='utf-8-sig')
        
        print(f"\n✅ Summarization complete!")
        print(f"📊 Total tokens used: {total_tokens:,}")
        print(f"💰 Estimated cost: ${self._estimate_cost(total_tokens):.4f}")
        
        results_df = pd.DataFrame(results)
        
        # 최종 저장
        if save_path:
            results_df.to_csv(save_path, index=False, encoding='utf-8-sig')
            print(f"💾 Results saved to: {save_path}")
        
        return results_df
    
    def _estimate_cost(self, tokens: int) -> float:
        """비용 추정 (대략적)"""
        # GPT-4o-mini 기준: $0.150 / 1M input tokens, $0.600 / 1M output tokens
        # 간단히 평균 $0.3 / 1M tokens로 계산
        cost_per_1m = {
            'gpt-4o-mini': 0.3,
            'gpt-4': 30.0,
            'gpt-3.5-turbo': 1.5
        }
        
        rate = cost_per_1m.get(self.model, 1.0)
        return (tokens / 1_000_000) * rate
    
    def analyze_summaries(self, results_df: pd.DataFrame) -> Dict:
        """요약 결과 분석"""
        print("\n" + "="*60)
        print("📈 Summary Analysis")
        print("="*60)
        
        analysis = {
            'total_conversations': len(results_df),
            'successful': results_df['success'].sum(),
            'failed': (~results_df['success']).sum(),
            'avg_turns': results_df['num_turns'].mean(),
            'avg_original_length': results_df['original_length'].mean(),
            'avg_summary_length': results_df['summary_length'].mean(),
            'compression_ratio': results_df['original_length'].mean() / 
                            results_df['summary_length'].mean(),
            'total_tokens': results_df['tokens_used'].sum(),
            'avg_tokens_per_conversation': results_df['tokens_used'].mean()
        }
        
        print(f"\n📊 Statistics:")
        print(f"   Total conversations: {analysis['total_conversations']}")
        print(f"   Successful: {analysis['successful']}")
        print(f"   Failed: {analysis['failed']}")
        print(f"   Success rate: {analysis['successful']/analysis['total_conversations']*100:.1f}%")
        print(f"\n📏 Length Statistics:")
        print(f"   Avg turns per conversation: {analysis['avg_turns']:.1f}")
        print(f"   Avg original length: {analysis['avg_original_length']:.0f} chars")
        print(f"   Avg summary length: {analysis['avg_summary_length']:.0f} chars")
        print(f"   Compression ratio: {analysis['compression_ratio']:.1f}x")
        print(f"\n💰 Cost Statistics:")
        print(f"   Total tokens: {analysis['total_tokens']:,}")
        print(f"   Avg tokens/conversation: {analysis['avg_tokens_per_conversation']:.0f}")
        print(f"   Total cost: ${self._estimate_cost(analysis['total_tokens']):.4f}")
        
        return analysis
    
    def visualize_results(self, results_df: pd.DataFrame, save_dir: str = 'outputs'):
        """결과 시각화"""
        Path(save_dir).mkdir(exist_ok=True)
        
        # 한글 폰트 설정
        try:
            plt.rcParams['font.family'] = 'AppleGothic'
            plt.rcParams['axes.unicode_minus'] = False
        except:
            pass
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 원본 vs 요약 길이
        axes[0, 0].scatter(results_df['original_length'], 
                        results_df['summary_length'],
                        alpha=0.5)
        axes[0, 0].set_xlabel('원본 길이 (문자)', fontsize=11)
        axes[0, 0].set_ylabel('요약 길이 (문자)', fontsize=11)
        axes[0, 0].set_title('원본 vs 요약 길이', fontsize=13, weight='bold')
        axes[0, 0].grid(alpha=0.3)
        
        # 2. 토큰 사용량 분포
        axes[0, 1].hist(results_df['tokens_used'], bins=30, 
                    color='skyblue', edgecolor='black')
        axes[0, 1].set_xlabel('사용 토큰 수', fontsize=11)
        axes[0, 1].set_ylabel('빈도', fontsize=11)
        axes[0, 1].set_title('토큰 사용량 분포', fontsize=13, weight='bold')
        axes[0, 1].grid(axis='y', alpha=0.3)
        
        # 3. 대화 턴 수 분포
        axes[1, 0].hist(results_df['num_turns'], bins=20,
                    color='lightgreen', edgecolor='black')
        axes[1, 0].set_xlabel('대화 턴 수', fontsize=11)
        axes[1, 0].set_ylabel('빈도', fontsize=11)
        axes[1, 0].set_title('대화 턴 수 분포', fontsize=13, weight='bold')
        axes[1, 0].grid(axis='y', alpha=0.3)
        
        # 4. 압축률 분포
        compression_ratio = results_df['original_length'] / results_df['summary_length']
        axes[1, 1].hist(compression_ratio, bins=30,
                    color='coral', edgecolor='black')
        axes[1, 1].set_xlabel('압축률 (배수)', fontsize=11)
        axes[1, 1].set_ylabel('빈도', fontsize=11)
        axes[1, 1].set_title('압축률 분포', fontsize=13, weight='bold')
        axes[1, 1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        save_path = f"{save_dir}/summary_analysis.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"📊 Visualization saved to: {save_path}")
    
    def create_report(self, 
                    results_df: pd.DataFrame,
                    analysis: Dict,
                    save_path: str = 'summary_report.md'):
        """최종 리포트 생성"""
        
        report = f"""# 🏥 진료 기록 요약 리포트

**생성 일시**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  
**사용 모델**: {self.model}

---

## 📊 전체 통계

| 항목 | 값 |
|------|-----|
| 총 대화 수 | {analysis['total_conversations']} |
| 성공 | {analysis['successful']} |
| 실패 | {analysis['failed']} |
| 성공률 | {analysis['successful']/analysis['total_conversations']*100:.1f}% |

---

## 📏 길이 통계

| 항목 | 평균 |
|------|------|
| 대화 턴 수 | {analysis['avg_turns']:.1f} |
| 원본 길이 | {analysis['avg_original_length']:.0f} 문자 |
| 요약 길이 | {analysis['avg_summary_length']:.0f} 문자 |
| 압축률 | {analysis['compression_ratio']:.1f}배 |

---

## 💰 비용 통계

| 항목 | 값 |
|------|-----|
| 총 토큰 사용 | {analysis['total_tokens']:,} |
| 평균 토큰/대화 | {analysis['avg_tokens_per_conversation']:.0f} |
| 예상 비용 | ${self._estimate_cost(analysis['total_tokens']):.4f} |

---

## 📝 요약 샘플 (처음 3개)

"""
        
        # 샘플 요약 추가
        for idx, row in results_df.head(3).iterrows():
            if row['success']:
                report += f"""
### 대화 {row['conversation_id']}

**원본 길이**: {row['original_length']} 문자  
**요약 길이**: {row['summary_length']} 문자  
**사용 토큰**: {row['tokens_used']}

**요약 내용**:
```
{row['summary']}
```

---
"""
        
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"📄 Report saved to: {save_path}")


def main():
    """메인 실행 함수"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Medical Conversation Summarization')
    
    parser.add_argument('--data', type=str, required=True,
                    help='/Users/admin/Downloads/medical_conversation_HealthCareMagic.xlsx')
    #api key 추가해야함
    parser.add_argument('--model', type=str, default='gpt-4o-mini',
                    choices=['gpt-4', 'gpt-4o-mini', 'gpt-3.5-turbo'],
                    help='Model to use')
    parser.add_argument('--max-conversations', type=int, default=10,
                    help='Maximum conversations to process (default: 10)')
    parser.add_argument('--delay', type=float, default=1.0,
                    help='Delay between API calls in seconds')
    parser.add_argument('--output-dir', type=str, default='outputs',
                    help='Output directory')
    
    args = parser.parse_args()
    
    # 출력 디렉토리 생성
    Path(args.output_dir).mkdir(exist_ok=True)
    
    print("\n" + "="*60)
    print("🏥 Medical Conversation Summarization System")
    print("="*60)
    
    # 1. 요약 시스템 초기화
    summarizer = MedicalConversationSummarizer(
        api_key=args.api_key,
        model=args.model
    )
    
    # 2. 데이터 로드
    df = summarizer.load_conversations(args.data)
    
    # 3. 배치 요약
    results_df = summarizer.batch_summarize(
        df,
        max_conversations=args.max_conversations,
        delay=args.delay,
        save_path=f"{args.output_dir}/summaries.csv"
    )
    
    # 4. 분석
    analysis = summarizer.analyze_summaries(results_df)
    
    # 5. 시각화
    summarizer.visualize_results(results_df, save_dir=args.output_dir)
    
    # 6. 리포트 생성
    summarizer.create_report(
        results_df,
        analysis,
        save_path=f"{args.output_dir}/summary_report.md"
    )
    
    print("\n✅ All tasks completed!")
    print(f"📂 Check results in: {args.output_dir}/")


if __name__ == "__main__":
    main()