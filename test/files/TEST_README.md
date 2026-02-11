# 의료 영상 Segmentation 모델 테스트 가이드

## 📁 파일 구조

```
test_medical_seg.py          # 메인 테스트 스크립트
run_test_interactive.py      # 대화형 실행 도구 (추천!)
run_test.sh                  # Bash 스크립트 실행 도구
TEST_README.md               # 이 파일
```

## 🚀 실행 방법

### 방법 1: 대화형 실행 (가장 쉬움!)

```bash
python3 run_test_interactive.py
```

이 방법을 사용하면:
- 모델 선택 (대장/위)
- 파라미터 설정 (이미지 크기, threshold 등)
- 자동 체크포인트 확인
- 모든 과정이 대화형으로 진행됨

### 방법 2: Bash 스크립트 실행

```bash
./run_test.sh
```

스크립트 내부의 `MODEL_TYPE` 변수를 수정:
- `MODEL_TYPE=1` → 대장 모델
- `MODEL_TYPE=2` → 위 모델

### 방법 3: 직접 실행 (고급)

#### 위 모델 테스트
```bash
python3 test_medical_seg.py \
    --checkpoint outputs/stomach_seg/best_model.pth \
    --organ 위 \
    --img-size 384 \
    --score-threshold 0.5 \
    --iou-threshold 0.5 \
    --max-samples 100 \
    --output-dir outputs/test_stomach
```

#### 대장 모델 테스트
```bash
python3 test_medical_seg.py \
    --checkpoint outputs/medical_seg/best_model.pth \
    --organ 대장 \
    --img-size 384 \
    --score-threshold 0.5 \
    --iou-threshold 0.5 \
    --max-samples 100 \
    --output-dir outputs/test_colon
```

#### 전체 데이터셋 테스트 (max-samples 제거)
```bash
python3 test_medical_seg.py \
    --checkpoint outputs/stomach_seg/best_model.pth \
    --organ 위 \
    --img-size 384 \
    --output-dir outputs/test_stomach_full
```

## ⚙️ 주요 파라미터 설명

| 파라미터 | 설명 | 기본값 | 권장값 |
|---------|------|--------|--------|
| `--checkpoint` | 모델 체크포인트 경로 (.pth) | 필수 | best_model.pth |
| `--organ` | 장기 타입 (대장/위) | '위' | - |
| `--img-size` | 이미지 리사이즈 크기 | 384 | 학습시 사용한 크기 |
| `--score-threshold` | 예측 신뢰도 threshold | 0.5 | 0.3-0.7 |
| `--iou-threshold` | IoU matching threshold | 0.5 | 0.5 |
| `--max-samples` | 최대 테스트 샘플 수 | None (전체) | 100 (빠른 테스트) |
| `--batch-size` | 배치 크기 | 4 | 2-8 |
| `--output-dir` | 결과 저장 디렉토리 | outputs/test_results | - |

## 📊 출력 결과

테스트가 완료되면 `output-dir`에 다음 파일들이 생성됩니다:

### 1. `test_results.json` - 전체 평가 지표
```json
{
  "detection": {
    "precision": 0.8523,
    "recall": 0.8103,
    "f1_score": 0.8308,
    "tp": 245, "fp": 42, "fn": 57
  },
  "segmentation": {
    "precision": 0.8234,
    "recall": 0.7856,
    "f1_score": 0.8041,
    "tp": 238, "fp": 51, "fn": 65
  },
  "box_iou": {
    "mean": 0.7234,
    "median": 0.7456,
    "std": 0.1234
  },
  "mask_iou": {
    "mean": 0.6891,
    "median": 0.7012,
    "std": 0.1456
  }
}
```

### 2. `confusion_matrix.png` - 혼동 행렬
클래스별 예측 정확도를 시각화한 히트맵

### 3. `iou_distribution.png` - IoU 분포
- 좌측: Bounding Box IoU 분포
- 우측: Segmentation Mask IoU 분포

### 4. `classification_report.txt` - 상세 리포트
```
              precision    recall  f1-score   support

          궤양       0.85      0.82      0.83       100
           암       0.88      0.85      0.87       120
          용종       0.82      0.79      0.80        95

    accuracy                           0.84       315
   macro avg       0.85      0.82      0.83       315
weighted avg       0.85      0.84      0.84       315
```

## 📈 평가 지표 해석

### Detection (Bounding Box)
- **Precision**: 예측한 것 중 실제로 맞은 비율 (높을수록 좋음)
- **Recall**: 실제 있는 것 중 찾아낸 비율 (높을수록 좋음)
- **F1-Score**: Precision과 Recall의 조화평균 (균형 지표)

### Segmentation (Mask)
- Detection과 동일한 지표이지만 픽셀 단위 마스크 기준

### IoU (Intersection over Union)
- **Box IoU**: 예측 박스와 실제 박스의 겹침 정도
- **Mask IoU**: 예측 마스크와 실제 마스크의 겹침 정도
- 0.5 이상이면 양호, 0.7 이상이면 우수

## 🔧 문제 해결

### 1. 체크포인트를 찾을 수 없음
```
❌ Model checkpoint not found
```
**해결책**: 
- 학습이 완료되었는지 확인
- `outputs/stomach_seg/` 또는 `outputs/medical_seg/` 폴더 확인
- `best_model.pth` 대신 `model_epoch5.pth` 등 사용

### 2. 메모리 부족
```
RuntimeError: CUDA out of memory
```
**해결책**:
- `--batch-size`를 줄이기 (4 → 2 → 1)
- `--max-samples`를 작게 설정 (100)

### 3. 데이터셋 경로 오류
```
❌ Error loading dataset
```
**해결책**:
- `--image-root`와 `--label-root` 경로 확인
- 해당 장기 폴더가 존재하는지 확인

### 4. 너무 느림
**해결책**:
- `--max-samples 50` 설정 (빠른 테스트)
- `--num-workers 0` 설정 (디버깅용)

## 💡 활용 팁

### 빠른 테스트 (개발 중)
```bash
python3 test_medical_seg.py \
    --checkpoint outputs/stomach_seg/best_model.pth \
    --organ 위 \
    --max-samples 20 \
    --batch-size 2
```

### 정밀 평가 (최종 평가)
```bash
python3 test_medical_seg.py \
    --checkpoint outputs/stomach_seg/best_model.pth \
    --organ 위 \
    --score-threshold 0.3 \
    --iou-threshold 0.5 \
    --output-dir outputs/test_final
```

### Threshold 민감도 분석
여러 threshold로 테스트:
```bash
for thresh in 0.3 0.5 0.7; do
    python3 test_medical_seg.py \
        --checkpoint outputs/stomach_seg/best_model.pth \
        --organ 위 \
        --score-threshold $thresh \
        --max-samples 100 \
        --output-dir outputs/test_thresh_$thresh
done
```

## 📞 도움말

문제가 발생하면:
1. `python3 test_medical_seg.py --help` 실행
2. 로그 메시지 확인
3. 데이터셋과 체크포인트 경로 재확인

---

**작성일**: 2026-01-29  
**버전**: 1.0
