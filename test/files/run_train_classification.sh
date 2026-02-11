#!/bin/bash
# Classification 모델 학습 실행 스크립트

echo "=============================================="
echo "의료 영상 Classification 모델 학습"
echo "=============================================="
echo ""

# ===== 설정 변경 가능 부분 =====

# 모델 선택
MODEL="resnet18"  # resnet18, resnet50, efficientnet_b0, efficientnet_b1

# 장기 선택
ORGAN="위"  # 대장 또는 위

# 학습 설정
IMG_SIZE=224
BATCH_SIZE=32
NUM_EPOCHS=30
LEARNING_RATE=0.001

# 데이터 설정
MAX_SAMPLES=500  # 제한하려면 숫자, 전체 사용하려면 주석처리
VAL_SPLIT=0.2

# 출력 디렉토리
OUTPUT_DIR="outputs/classification_${ORGAN}_${MODEL}"

# ==============================

echo "Configuration:"
echo "  Model: $MODEL"
echo "  Organ: $ORGAN"
echo "  Image size: ${IMG_SIZE}"
echo "  Batch size: $BATCH_SIZE"
echo "  Epochs: $NUM_EPOCHS"
echo "  Learning rate: $LEARNING_RATE"
echo "  Max samples: ${MAX_SAMPLES:-All}"
echo "  Validation split: $VAL_SPLIT"
echo "  Output: $OUTPUT_DIR"
echo ""

read -p "▶ Start training? (y/n): " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]
then
    echo "Training cancelled."
    exit 1
fi

# 실행
if [ -z "$MAX_SAMPLES" ]; then
    # MAX_SAMPLES 없음
    python3 train_classification.py \
        --model $MODEL \
        --organ "$ORGAN" \
        --img-size $IMG_SIZE \
        --batch-size $BATCH_SIZE \
        --num-epochs $NUM_EPOCHS \
        --lr $LEARNING_RATE \
        --val-split $VAL_SPLIT \
        --output-dir "$OUTPUT_DIR" \
        --pretrained \
        --num-workers 4
else
    # MAX_SAMPLES 있음
    python3 train_classification.py \
        --model $MODEL \
        --organ "$ORGAN" \
        --img-size $IMG_SIZE \
        --batch-size $BATCH_SIZE \
        --num-epochs $NUM_EPOCHS \
        --lr $LEARNING_RATE \
        --val-split $VAL_SPLIT \
        --max-samples $MAX_SAMPLES \
        --output-dir "$OUTPUT_DIR" \
        --pretrained \
        --num-workers 4
fi

echo ""
echo "✅ Training completed!"
echo "📊 Results saved to: $OUTPUT_DIR"