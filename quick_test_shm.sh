#!/bin/bash

# 快速测试共享内存功能的示例脚本
# 这个脚本展示如何启动生产者和消费者，验证共享内存是否工作正常

set -e

BUILD_DIR="/home/ling/stitch/build"
SOURCE_DIR="/home/ling/stitch"

echo "╔════════════════════════════════════════════════════════╗"
echo "║       Stitch GPU 共享内存快速测试                     ║"
echo "║       Stitch GPU IPC Quick Test                         ║"
echo "╚════════════════════════════════════════════════════════╝"
echo ""

# 环境设置
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="$BUILD_DIR:$SOURCE_DIR/install/lib:$LD_LIBRARY_PATH"

# 检查编译状态
if [ ! -f "$BUILD_DIR/test_shm_producer" ] || [ ! -f "$BUILD_DIR/test_shm_consumer" ]; then
    echo "❌ 测试程序未编译，正在编译..."
    cd "$BUILD_DIR"
    cmake .. > /dev/null 2>&1
    make test_shm_producer test_shm_consumer 2>&1 | grep -E "Built|error"
    cd -
fi

echo ""
echo "📋 测试配置:"
echo "  • 构建目录: $BUILD_DIR"
echo "  • GPU: $CUDA_VISIBLE_DEVICES"
echo "  • Pipeline ID: 0"
echo ""

# 清理旧文件
echo "🧹 清理旧的共享内存..."
rm -f /dev/shm/stitch_ipc_* 2>/dev/null || true

echo ""
echo "▶ 测试 1: 单消费者测试 (5秒)"
echo "─────────────────────────────────"

# 启动生产者
echo "启动生产者进程..."
"$BUILD_DIR/test_shm_producer" 0 > /tmp/producer.log 2>&1 &
PRODUCER_PID=$!
echo "  PID: $PRODUCER_PID"

sleep 1

# 启动消费者
echo "启动消费者进程..."
"$BUILD_DIR/test_shm_consumer" 0 5000 > /tmp/consumer.log 2>&1 &
CONSUMER_PID=$!
echo "  PID: $CONSUMER_PID"

# 运行 5 秒
sleep 5

# 停止进程
echo "停止进程..."
kill $PRODUCER_PID 2>/dev/null || true
kill $CONSUMER_PID 2>/dev/null || true
sleep 1

echo ""
echo "📊 测试结果:"
echo "─────────────────────────────────"

# 分析生产者日志
PRODUCER_FRAMES=$(grep "✓ OK" /tmp/producer.log | wc -l)
PRODUCER_ERRORS=$(grep "FAIL" /tmp/producer.log | wc -l)

echo "生产者 (Producer):"
echo "  • 成功发布: $PRODUCER_FRAMES 帧 ✓"
echo "  • 失败次数: $PRODUCER_ERRORS 次 $([ $PRODUCER_ERRORS -eq 0 ] && echo '✓' || echo '❌')"

# 分析消费者日志
CONSUMER_FRAMES=$(grep "✓ OK" /tmp/consumer.log | wc -l)
CONSUMER_ERRORS=$(grep "ERROR" /tmp/consumer.log | wc -l)

echo "消费者 (Consumer):"
echo "  • 接收帧数: $CONSUMER_FRAMES 帧 ✓"
echo "  • 错误次数: $CONSUMER_ERRORS 次 $([ $CONSUMER_ERRORS -eq 0 ] && echo '✓' || echo '❌')"

echo ""
if [ $PRODUCER_FRAMES -gt 0 ] && [ $CONSUMER_FRAMES -gt 0 ] && \
   [ $PRODUCER_ERRORS -eq 0 ] && [ $CONSUMER_ERRORS -eq 0 ]; then
    echo "✅ 测试成功！共享内存功能正常"
    EXIT_CODE=0
else
    echo "❌ 测试失败，请检查日志："
    echo "   • 生产者日志: /tmp/producer.log"
    echo "   • 消费者日志: /tmp/consumer.log"
    EXIT_CODE=1
fi

echo ""
echo "═════════════════════════════════════════════════════════"

exit $EXIT_CODE
