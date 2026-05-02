#!/bin/bash
# 批量评估TUM数据集序列的RPE

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

# 创建结果汇总文件
RESULT_FILE="ORB-SLAM3_data_tum/rpe_results_summary.txt"
echo "RPE Translation Error Summary (delta=1m, all_pairs)" > $RESULT_FILE
echo "=================================================" >> $RESULT_FILE
echo "Date: $(date)" >> $RESULT_FILE
echo "" >> $RESULT_FILE

# 序列列表
SEQUENCES=("walking_hs" "walking_rpy" "walking_static" "walking_xyz")

for seq in "${SEQUENCES[@]}"; do
    echo "Processing $seq..."
    SEQ_DIR="ORB-SLAM3_data_tum/$seq"
    GT_FILE="$SEQ_DIR/groundtruth.txt"
    EST_FILE="$SEQ_DIR/CameraTrajectory.txt"
    PLOT_FILE="$SEQ_DIR/rpe_trans.png"
    
    # 运行评估
    OUTPUT=$(python3 evaluation/plot_rpe.py "$GT_FILE" "$EST_FILE" -d 1 -u m -o "$PLOT_FILE" 2>&1)
    
    # 提取RMSE和Std
    RMSE=$(echo "$OUTPUT" | grep "RMSE:" | awk '{print $2}')
    STD=$(echo "$OUTPUT" | grep "Std:" | awk '{print $2}')
    MEAN=$(echo "$OUTPUT" | grep "Mean:" | awk '{print $2}')
    
    # 写入汇总文件
    echo "Sequence: $seq" >> $RESULT_FILE
    echo "  RMSE: $RMSE m" >> $RESULT_FILE
    echo "  Mean: $MEAN m" >> $RESULT_FILE
    echo "  Std:  $STD m" >> $RESULT_FILE
    echo "  Plot: $PLOT_FILE" >> $RESULT_FILE
    echo "" >> $RESULT_FILE
    
    echo "  Done: RMSE=$RMSE, Std=$STD"
done

echo ""
echo "All done! Results saved to: $RESULT_FILE"
echo ""
cat $RESULT_FILE
