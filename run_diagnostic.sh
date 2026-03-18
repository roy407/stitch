#!/bin/bash
# 诊断脚本 - 捕获前 20 帧的详细日志

PROJECT_DIR="/home/ling/stitch"
BUILD_DIR="$PROJECT_DIR/build"

echo "========================================="
echo "GPU IPC 诊断 - 捕获详细日志"
echo "========================================="
echo ""
echo "📝 已启用前 10 帧的详细诊断日志"
echo ""

# 清理之前的运行
pkill -f "stitch_app|start_camera|ai_demo" 2>/dev/null || true
sleep 2

echo "🚀 启动 AI 管道..."
cd "$PROJECT_DIR"
timeout 25 bash start_camera.sh -c cam10 2>&1 | grep -E "AIConsumer|publish|Frame|Failed|Ring buffer|IPC" > /tmp/ai_pipeline.log &
sleep 3

echo "🚀 启动 AI 消费者（等待 20 秒快速诊断）..."
timeout 20 "$BUILD_DIR/ai_demo" 0 2>&1 | head -50 > /tmp/ai_consumer.log &

sleep 3

echo ""
echo "========================================="
echo "📊 生产者端诊断输出"
echo "========================================="
echo ""
cat /tmp/ai_pipeline.log | head -30

echo ""
echo "========================================="
echo "📊 消费者端诊断输出"
echo "========================================="
echo ""
cat /tmp/ai_consumer.log | head -30

echo ""
echo "========================================="
echo "🔍 关键诊断数据"
echo "========================================="
echo ""

# 检查 UV 指针是否为 nullptr
echo "✓ 生产者端 UV 指针："
grep "UV_ptr=" /tmp/ai_pipeline.log | head -5 || echo "  (无诊断日志)"

echo ""
echo "✓ 发布失败原因："
grep "Failed to publish\|Failed to copy" /tmp/ai_pipeline.log | head -5 || echo "  (无失败)"

echo ""  
echo "✓ Ring buffer 状态："
grep "Ring buffer" /tmp/ai_pipeline.log | head -3 || echo "  (正常)"

echo ""
echo "✓ 消费者接收情况："
grep "已接收\|等待新帧\|Register" /tmp/ai_consumer.log | head -10 || echo "  (等待中)"

echo ""
echo "========================================="
echo "📁 完整日志保存在："
echo "   生产者: /tmp/ai_pipeline.log"
echo "   消费者: /tmp/ai_consumer.log"
echo "========================================="

# 清理进程
pkill -f "stitch_app|start_camera|ai_demo" 2>/dev/null || true
