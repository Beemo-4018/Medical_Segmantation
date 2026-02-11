#!/bin/bash
# 대장/위 모델 테스트 실행 예제

echo "=============================================="
echo "의료 영상 Segmentation 모델 테스트"
echo "=============================================="
echo ""

# ===== 설정 변경 가능 부분 =====

# 모델 선택 (1: 대장, 2: 위)
MODEL_TYPE=1

# 기타 설정
IMAGE_SIZE=384
SCORE_THRESHOLD=0.5
IOU_THRESHOLD=0.5
MAX_SAMPLES=100  # 테스트할 최대 샘플 수 (전체 테스트: 제거하거나 None)

# ==============================

if [ "$MODEL_TYPE" -eq 1 ]; then
    echo "📂 Testing COLON model..."
    CHECKPOINT="/Users/admin/Downloads/medical_segmentation/outputs/colon_seg/model_epoch10.pth"
    ORGAN="대장"
    OUTPUT_DIR="outputs/test_colon"
elif [ "$MODEL_TYPE" -eq 2 ]; then
    echo "📂 Testing STOMACH model..."
    CHECKPOINT="/Users/admin/Downloads/medical_segmentation/outputs/stomach_seg/best_model.pth"
    ORGAN="위"
    OUTPUT_DIR="outputs/test_stomach"
else
    echo "❌ Invalid MODEL_TYPE! Use 1 for colon, 2 for stomach"
    exit 1
fi

# 체크포인트 존재 확인
if [ ! -f "$CHECKPOINT" ]; then
    echo "❌ Model checkpoint not found: $CHECKPOINT"
    echo "💡 Available checkpoints:"
    find outputs -name "*.pth" 2>/dev/null
    exit 1
fi

echo ""
echo "Configuration:"
echo "  Model: $CHECKPOINT"
echo "  Organ: $ORGAN"
echo "  Image size: ${IMAGE_SIZE}x${IMAGE_SIZE}"
echo "  Score threshold: $SCORE_THRESHOLD"
echo "  IoU threshold: $IOU_THRESHOLD"
echo "  Max samples: $MAX_SAMPLES"
echo "  Output: $OUTPUT_DIR"
echo ""

# 실행
python3 /Users/admin/Downloads/medical_segmentation/test/files/test_medical_seg.py \
    --checkpoint "$CHECKPOINT" \
    --organ "$ORGAN" \
    --img-size $IMAGE_SIZE \
    --score-threshold $SCORE_THRESHOLD \
    --iou-threshold $IOU_THRESHOLD \
    --max-samples $MAX_SAMPLES \
    --output-dir "$OUTPUT_DIR" \
    --batch-size 4 \
    --num-workers 0

echo ""
echo "✅ Test completed!"
echo "📊 Results saved to: $OUTPUT_DIR"
echo ""
echo "Generated files:"
echo "  - test_results.json          (전체 지표)"
echo "  - confusion_matrix.png       (혼동 행렬)"
echo "  - iou_distribution.png       (IoU 분포)"
echo "  - classification_report.txt  (분류 리포트)"
