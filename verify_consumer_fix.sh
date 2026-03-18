#!/bin/bash
# 验证消费者连接修复

cat << 'EOF'
╔════════════════════════════════════════════════════════════════════╗
║            消费者连接问题修复  - 验证清单                         ║
║          Consumer Connection Fix - Verification Checklist          ║
╚════════════════════════════════════════════════════════════════════╝

【已应用的修复】
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

✅ 修复 1: O_RDONLY → O_RDWR
   文件: components/shm/src/stitch_ipc_consumer.cpp
   行号: 50
   原因: 消费者需要写权限来更新自己的状态

✅ 修复 2: PROT_READ → PROT_READ | PROT_WRITE
   文件: components/shm/src/stitch_ipc_consumer.cpp  
   行号: 65
   原因: mmap 必须有写权限才能写入共享内存

✅ 修复 3: 添加防御性检查
   文件: components/shm/src/stitch_ipc_consumer.cpp
   行号: 220+
   内容: 
   • 验证 consumers 数组指针有效性
   • 检查数组索引是否越界
   • 改进错误处理

【修复原理】
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

问题: 消费者段错误（SIGSEGV）
原因: 尝试写入只读内存

  消费者流程:
    1. attach_shm() 打开 SHM 为只读
    2. import_gpu_handles() 导入 GPU 句柄
    3. connect() 尝试写入 consumers[i]
    4. ❌ 段错误 (写入只读内存)

解决方案:
  1. 改为读写打开 (O_RDWR)
  2. 改为读写映射 (PROT_READ | PROT_WRITE)
  3. 添加防御检查确保指针有效

【编译命令】
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

cd /home/ling/stitch/build
cmake ..
make -j4 stitch_ipc test_shm_consumer test_shm_producer

【快速测试】
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. 自动化测试 (5 秒)
   bash /home/ling/stitch/quick_test_shm.sh 0 5

2. 手动测试
   • 终端 1: ./test_shm_producer 0
   • 终端 2: ./test_shm_consumer 0 5000

【预期结果】
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

✅ 消费者可以成功连接 SHM
✅ 消费者可以成功导入 GPU 句柄
✅ 消费者可以成功注册到 consumers[] 数组
✅ 消费者可以成功接收帧
✅ 多个消费者可以并发运行

【文档】
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

详细说明: CONSUMER_FIX_DETAILS.md
          - 问题诊断
          - 修复方案
          - 验证方法
          - 安全性考虑

【修改文件清单】
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

修改的文件: components/shm/src/stitch_ipc_consumer.cpp
  • 第 50 行: O_RDONLY → O_RDWR
  • 第 65 行: PROT_READ → PROT_READ | PROT_WRITE
  • 第 220+ 行: 添加防御性检查

【下一步】
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. [ ] 重新编译
2. [ ] 运行测试
3. [ ] 验证结果
4. [ ] (可选) 修复格式化字符串警告

═══════════════════════════════════════════════════════════════════
EOF

echo ""
echo "修复已应用！"
echo "详细信息请查看: CONSUMER_FIX_DETAILS.md"
