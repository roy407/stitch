#!/bin/bash
# 编译修复后的共享内存模块

set -e

cd /home/ling/stitch/build

echo "重新编译 IPC 库和测试程序..."

# 清理旧的编译对象
rm -f components/shm/CMakeFiles/stitch_ipc.dir/src/stitch_ipc_consumer.cpp.o
rm -f CMakeFiles/test_shm_consumer.dir/test_shm_consumer.cpp.o

# 重新配置
cmake .. > /dev/null 2>&1

# 编译
make -j4 stitch_ipc 2>&1 | grep -E "Linking|Built|error"
make -j4 test_shm_consumer 2>&1 | grep -E "Linking|Built|error"
make -j4 test_shm_producer 2>&1 | grep -E "Linking|Built|error"

echo ""
echo "编译完成"
echo "生成的可执行文件:"
ls -lh test_shm_consumer test_shm_producer 2>&1

echo ""
echo "清理旧的 SHM..."
rm -f /dev/shm/stitch_ipc_*

echo ""
echo "准备测试..."
