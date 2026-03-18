#!/bin/bash

# AI 消费进程启动脚本
# 用法: ./run_ai_demo.sh [pipeline_id] [数量]

set -e

STITCH_ROOT="/home/ling/stitch"
BUILD_DIR="$STITCH_ROOT/build"
SHM_LIB_DIR="$BUILD_DIR/components/shm"

# 参数
PIPELINE_ID=${1:-0}
NUM_CONSUMERS=${2:-1}

# 检查环境
if [ ! -f "$BUILD_DIR/ai_demo" ]; then
    echo "❌ 错误: ai_demo 可执行文件不存在"
    echo "请先编译项目:"
    echo "  cd $STITCH_ROOT"
    echo "  mkdir -p build && cd build"
    echo "  cmake .."
    echo "  make -j\$(nproc)"
    exit 1
fi

if [ ! -f "$SHM_LIB_DIR/libstitch_ipc.so" ]; then
    echo "❌ 错误: libstitch_ipc.so 库不存在"
    exit 1
fi

# 设置环境变量
export LD_LIBRARY_PATH="$SHM_LIB_DIR:$LD_LIBRARY_PATH"

echo "=========================================="
echo "  AI 消费进程启动脚本"
echo "=========================================="
echo ""
echo "配置:"
echo "  • 构建目录: $BUILD_DIR"
echo "  • Pipeline ID: $PIPELINE_ID"
echo "  • 启动消费者数: $NUM_CONSUMERS"
echo "  • LD_LIBRARY_PATH: $LD_LIBRARY_PATH"
echo ""

# 检查拼接进程是否运行
if ! pgrep -f "stitch_app" > /dev/null; then
    echo "⚠️  警告: 未检测到拼接进程运行"
    echo "请在另一个终端启动拼接进程:"
    echo ""
    echo "  export LD_LIBRARY_PATH=$SHM_LIB_DIR:$LD_LIBRARY_PATH"
    echo "  $BUILD_DIR/stitch_app $STITCH_ROOT/resource/cam10.json"
    echo ""
fi

echo "启动 $NUM_CONSUMERS 个 AI 消费进程..."
echo ""

# 启动多个消费进程
for ((i = 0; i < NUM_CONSUMERS; i++)); do
    if [ $NUM_CONSUMERS -eq 1 ]; then
        # 单消费者 - 前台运行（Ctrl+C 退出）
        echo "[主进程] 启动 AI 消费者 (pipeline=$PIPELINE_ID)"
        "$BUILD_DIR/ai_demo" "$PIPELINE_ID"
    else
        # 多消费者 - 后台运行
        echo "[子进程 $((i+1))] 启动 AI 消费者 (pipeline=$PIPELINE_ID)..."
        "$BUILD_DIR/ai_demo" "$PIPELINE_ID" &
        PIDS[$i]=$!
        sleep 0.5  # 避免消费者同时连接
    fi
done

if [ $NUM_CONSUMERS -gt 1 ]; then
    echo ""
    echo "✓ 所有消费进程已启动"
    echo "按 Ctrl+C 停止所有进程"
    echo ""
    
    # 等待所有后台进程
    for pid in "${PIDS[@]}"; do
        wait "$pid" 2>/dev/null || true
    done
    
    echo ""
    echo "所有消费者已停止"
fi
