#!/bin/bash

# 共享内存测试脚本
# 用法: ./test_shm.sh [pipeline_id] [producer_duration]

PIPELINE_ID=${1:-0}
PRODUCER_DURATION=${2:-10}  # 秒

BUILD_DIR="/home/ling/stitch/build"
EXPORT_CMD="export CUDA_VISIBLE_DEVICES=0; export LD_LIBRARY_PATH=$BUILD_DIR:$BUILD_DIR/../install/lib:\$LD_LIBRARY_PATH"

echo "========================================"
echo "  共享内存集成测试 v1.0"
echo "========================================"
echo ""
echo "测试配置:"
echo "  • Pipeline ID: $PIPELINE_ID"
echo "  • 生产者运行时间: $PRODUCER_DURATION 秒"
echo ""

# 检查可执行文件是否存在
if [ ! -f "$BUILD_DIR/test_shm_producer" ]; then
    echo "[ERROR] 找不到 test_shm_producer，请先编译"
    exit 1
fi

if [ ! -f "$BUILD_DIR/test_shm_consumer" ]; then
    echo "[ERROR] 找不到 test_shm_consumer，请先编译"
    exit 1
fi

echo "[信息] 启动生产者..."
eval "$EXPORT_CMD" && "$BUILD_DIR/test_shm_producer" $PIPELINE_ID &
PRODUCER_PID=$!
echo "[信息] 生产者进程 ID: $PRODUCER_PID"
echo ""

# 等待生产者初始化
sleep 1

echo "[信息] 启动消费者..."
eval "$EXPORT_CMD" && "$BUILD_DIR/test_shm_consumer" $PIPELINE_ID 5000 &
CONSUMER_PID=$!
echo "[信息] 消费者进程 ID: $CONSUMER_PID"
echo ""

# 监视运行
echo "[信息] 测试正在运行，${PRODUCER_DURATION} 秒后停止..."
sleep $PRODUCER_DURATION

# 停止生产者
echo ""
echo "[信息] 停止生产者..."
kill $PRODUCER_PID 2>/dev/null
wait $PRODUCER_PID 2>/dev/null

# 等待消费者接收最后几帧
sleep 1

# 停止消费者
echo "[信息] 停止消费者..."
kill $CONSUMER_PID 2>/dev/null
wait $CONSUMER_PID 2>/dev/null

echo ""
echo "========================================"
echo "  测试完成"
echo "========================================"
