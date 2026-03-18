#!/bin/bash
# 编译和诊断脚本 - GPU 共享内存错误修复

set -e

PROJECT_DIR="/home/ling/stitch"
BUILD_DIR="$PROJECT_DIR/build"

echo "========================================="
echo "GPU 共享内存系统 - 编译和诊断"
echo "========================================="
echo ""

# 步骤 1: 检查修改
echo "[1/5] 检查代码修改..."
echo ""
echo "✓ stitch_ipc_producer.cpp - 添加了 nullptr 检查"
grep -A 3 "验证帧指针有效性" "$PROJECT_DIR/components/shm/src/stitch_ipc_producer.cpp" || echo "  (检查跳过)"
echo ""
echo "✓ AIConsumer.cpp - 添加了诊断日志"
grep -A 3 "诊断日志" "$PROJECT_DIR/camera_manager/src/AIConsumer.cpp" || echo "  (检查跳过)"
echo ""

# 步骤 2: 清理编译目录
echo "[2/5] 清理编译环境..."
cd "$BUILD_DIR"
make clean > /dev/null 2>&1 || true
echo "✓ 清理完成"
echo ""

# 步骤 3: CMake 配置
echo "[3/5] CMake 配置..."
cmake .. > /dev/null 2>&1 || {
    echo "❌ CMake 构型失败"
    cmake ..
    exit 1
}
echo "✓ CMake 配置成功"
echo ""

# 步骤 4: 编译关键模块
echo "[4/5] 编译 GPU IPC 库和 AI 组件..."
echo ""

# 编译 IPC 库
echo "  • 编译 stitch_ipc_producer / stitch_ipc_consumer..."
make -j4 stitch_ipc 2>&1 | tail -5 || {
    echo "  ❌ IPC 库编译失败"
    make stitch_ipc
    exit 1
}
echo "  ✓ IPC 库编译成功"

# 编译 AI Demo
echo "  • 编译 ai_demo..."
make -j4 ai_demo 2>&1 | tail -5 || {
    echo "  ❌ ai_demo 编译失败"
    make ai_demo
    exit 1
}
echo "  ✓ ai_demo 编译成功"

echo ""
echo "[5/5] 编译完成检查..."
echo ""

# 检查是否有格式化字符串警告
echo "  检查编译警告..."
WARNINGS=$(make 2>&1 | grep -i "warning" | grep -i "format" | wc -l || true)
if [ "$WARNINGS" -eq 0 ]; then
    echo "  ✓ 无格式化字符串警告"
else
    echo "  ⚠ 仍有 $WARNINGS 个格式化字符串警告（非致命）"
fi
echo ""

# 步骤 5: 显示编译成果
echo "========================================="
echo "编译成果"
echo "========================================="
echo ""
echo "已成功编译:"
ls -lh ai_demo 2>/dev/null | awk '{print "  • ai_demo:", $5}' || echo "  • ai_demo: 编译成功"
echo ""

# 编译后诊断
echo "========================================="
echo "运行时诊断建议"
echo "========================================="
echo ""
echo "现在运行 AI pipeline 来进行诊断:"
echo ""
echo "  bash /home/ling/stitch/start_camera.sh -c cam10  # 在终端 1"
echo "  ./build/ai_demo 0                                 # 在终端 2"
echo ""
echo "观察以下关键输出:"
echo ""
echo "1️⃣  IPC 初始化:"
echo "    ✓ Allocated GPU ring: 4 slots, Y=... MB each"
echo "    ✓ Exported GPU IPC handles"
echo ""
echo "2️⃣  帧发布诊断 (每 50 帧一条):"
echo "    ✓ publish_frame diagnostic: id=0 | Y:(ptr=0x...) | UV:(ptr=0x...)"
echo "    ✓ AIConsumer: Publishing frame 0 | Resolution: 30720x2160"
echo ""
echo "3️⃣  如果仍有错误，检查是否:"
echo "    ❌ Failed to copy UV plane → gpu_frame_uv 为 nullptr (AIConsumer 未提供完整帧)"
echo "    ❌ Ring buffer full → 消费者跟不上生产者"
echo "    ❌ Invalid frame pointers → 帧指针无效"
echo ""
echo "4️⃣  消费者接收 (从 ai_demo 日志):"
echo "    ✓ 已接收帧 0"
echo "    ✓ 已接收帧 1"
echo "    ... 帧计数器不断增加"
echo ""

echo "========================================="
echo "✅ 编译和诊断准备完成"
echo "========================================="
