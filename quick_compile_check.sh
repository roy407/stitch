#!/bin/bash
# 快速编译验证 - 指针格式化修复

cd /home/ling/stitch/build

echo "清理旧编译..."
make clean > /dev/null 2>&1

echo "配置 CMake..."
cmake .. > /dev/null 2>&1

echo "编译 AIConsumer 模块..."
# 只编译 AIConsumer 相关的代码，不编译整个项目
g++ -c /home/ling/stitch/camera_manager/src/AIConsumer.cpp \
    -I/home/ling/stitch/camera_manager/include \
    -I/home/ling/stitch/camera_manager/../core/utils/include \
    -I/home/ling/stitch/camera_manager/../components/shm/include \
    -I/usr/local/include \
    -std=c++17 -fPIC -O2 \
    -o /tmp/AIConsumer_test.o 2>&1 | head -20

if [ $? -eq 0 ]; then
    echo "✅ AIConsumer.cpp 编译成功"
else
    echo "❌ AIConsumer.cpp 编译失败，输出如下："
    g++ -c /home/ling/stitch/camera_manager/src/AIConsumer.cpp \
        -I/home/ling/stitch/camera_manager/include \
        -I/home/ling/stitch/camera_manager/../core/utils/include \
        -I/home/ling/stitch/camera_manager/../components/shm/include \
        -I/usr/local/include \
        -std=c++17 -fPIC -O2 \
        -o /tmp/AIConsumer_test.o 2>&1
fi

echo ""
echo "编译 stitch_ipc_producer 模块..."
g++ -c /home/ling/stitch/components/shm/src/stitch_ipc_producer.cpp \
    -I/home/ling/stitch/components/shm/include \
    -I/home/ling/stitch/core/utils/include \
    -I/usr/local/cuda/include \
    -I/usr/local/include \
    -std=c++17 -fPIC -O2 \
    -o /tmp/stitch_ipc_producer_test.o 2>&1 | head -20

if [ $? -eq 0 ]; then
    echo "✅ stitch_ipc_producer.cpp 编译成功"
else
    echo "❌ stitch_ipc_producer.cpp 编译失败"
fi

echo ""
echo "修改验证：检查是否已转换指针为 void*"
grep -n "(void\*)" /home/ling/stitch/camera_manager/src/AIConsumer.cpp | grep "gpu_y\|gpu_uv\|data\[0\]\|data\[1\]"
echo ""
grep -n "(void\*)" /home/ling/stitch/components/shm/src/stitch_ipc_producer.cpp | grep "gpu_frame_y\|gpu_frame_uv"
