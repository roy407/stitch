#!/bin/bash

# 完整演示启动脚本：同时启动拼接进程和 AI 消费进程
# 用法: ./demo_full.sh [配置文件] [pipeline_id] [AI消费者数]

set -e

STITCH_ROOT="/home/ling/stitch"
BUILD_DIR="$STITCH_ROOT/build"
SHM_LIB_DIR="$BUILD_DIR/components/shm"

# 参数
CONFIG_FILE=${1:-"$STITCH_ROOT/resource/cam10.json"}
PIPELINE_ID=${2:-0}
NUM_CONSUMERS=${3:-1}

# 检查配置文件
if [ ! -f "$CONFIG_FILE" ]; then
    echo "❌ 错误: 配置文件不存在: $CONFIG_FILE"
    exit 1
fi

# 检查可执行文件
if [ ! -f "$BUILD_DIR/stitch_app" ]; then
    echo "❌ 错误: stitch_app 可执行文件不存在"
    echo "请先编译项目"
    exit 1
fi

if [ ! -f "$BUILD_DIR/ai_demo" ]; then
    echo "❌ 错误: ai_demo 可执行文件不存在"
    echo "请先编译项目"
    exit 1
fi

# 设置环境变量
export LD_LIBRARY_PATH="$SHM_LIB_DIR:$LD_LIBRARY_PATH"

echo "=========================================="
echo "  拼接 + AI 完整演示"
echo "=========================================="
echo ""
echo "配置:"
echo "  • 配置文件: $CONFIG_FILE"
echo "  • Pipeline ID: $PIPELINE_ID"
echo "  • AI 消费者数: $NUM_CONSUMERS"
echo ""

# 检查已存在的进程
if pgrep -f "stitch_app" > /dev/null; then
    echo "⚠️  拼接进程已在运行，将使用现有的拼接进程"
    echo "如需重启，请先运行: pkill -f stitch_app"
else
    echo "启动拼接进程..."
    # 启动拼接进程（后台）
    "$BUILD_DIR/stitch_app" "$CONFIG_FILE" &
    STITCH_PID=$!
    echo "✓ 拼接进程已启动 (PID=$STITCH_PID)"
    
    # 等待拼接进程初始化
    sleep 2
fi

echo ""
echo "启动 $NUM_CONSUMERS 个 AI 消费进程..."
echo ""

# 保存消费进程的 PID
CONSUMER_PIDS=()

# 启动消费进程
for ((i = 0; i < NUM_CONSUMERS; i++)); do
    echo "[消费者 $((i+1))/$NUM_CONSUMERS] 启动..."
    
    if [ $NUM_CONSUMERS -eq 1 ]; then
        # 单消费者 - 前台运行
        "$BUILD_DIR/ai_demo" "$PIPELINE_ID"
    else
        # 多消费者 - 后台运行
        "$BUILD_DIR/ai_demo" "$PIPELINE_ID" > /tmp/ai_demo_$i.log 2>&1 &
        CONSUMER_PIDS+=($!)
        sleep 0.5
    fi
done

if [ $NUM_CONSUMERS -gt 1 ]; then
    echo ""
    echo "✓ 所有消费进程已启动"
    echo ""
    echo "日志文件:"
    for ((i = 0; i < NUM_CONSUMERS; i++)); do
        echo "  • 消费者 $((i+1)): tail -f /tmp/ai_demo_$i.log"
    done
    echo ""
    echo "监控进程:"
    echo "  • 拼接进程:   ps aux | grep stitch_app"
    echo "  • 消费进程:   ps aux | grep ai_demo"
    echo ""
    echo "按 Ctrl+C 停止所有进程..."
    echo ""
    
    # 设置 trap 处理退出
    cleanup() {
        echo ""
        echo "清理进程..."
        
        # 杀死所有消费进程
        for pid in "${CONSUMER_PIDS[@]}"; do
            kill "$pid" 2>/dev/null || true
        done
        
        # 杀死拼接进程（如果是我们启动的）
        if [ ! -z "$STITCH_PID" ]; then
            kill "$STITCH_PID" 2>/dev/null || true
        fi
        
        echo "所有进程已停止"
        exit 0
    }
    
    trap cleanup SIGINT SIGTERM
    
    # 等待所有进程
    wait "${CONSUMER_PIDS[@]}" 2>/dev/null || true
    if [ ! -z "$STITCH_PID" ]; then
        wait "$STITCH_PID" 2>/dev/null || true
    fi
fi

echo ""
echo "演示完成"
