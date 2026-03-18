# 共享内存测试文档

## 📋 概述

本文档说明如何使用测试程序验证 Stitch GPU 共享内存（IPC）功能是否正常工作。

## 🔧 编译状态

### 编译结果
✅ **成功编译，仅有安全警告**

编译日志中有几个 **可修复的格式化字符串警告**（`-Wformat`），这些都是非关键的：
- 文件: `stitch_ipc_producer.cpp` 和 `stitch_ipc_consumer.cpp`
- 类型: `uint64_t` vs `long long unsigned int` 格式转换
- 影响: **无** - 代码功能正常，仅是编译器建议

**其他警告**（可忽略）:
- NVCC 弃用警告（GPU 架构支持）
- CUDA IPC 导出成功
- 所有库和测试程序成功链接

## 🚀 快速测试（2分钟）

### 方法 1: 使用测试脚本（推荐）

```bash
cd /home/ling/stitch

# 基础测试（10秒）
bash test_shm.sh 0 10

# 或指定 Pipeline 和运行时长
bash test_shm.sh 1 20   # Pipeline 1, 运行 20 秒
```

### 方法 2: 手动启动（用于调试）

#### 终端 1 - 启动生产者
```bash
cd /home/ling/stitch/build
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH=/home/ling/stitch/build:/home/ling/stitch/install/lib:$LD_LIBRARY_PATH

./test_shm_producer 0   # Pipeline ID = 0
```

#### 终端 2 - 启动消费者
```bash
cd /home/ling/stitch/build
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH=/home/ling/stitch/build:/home/ling/stitch/install/lib:$LD_LIBRARY_PATH

./test_shm_consumer 0   # Pipeline ID = 0
```

## 📊 测试输出示例

### 生产者输出

```
========================================
   共享内存生产者测试 v1.0
========================================

[生产者] 配置参数:
  • Pipeline ID: 0
  • GPU ID: 0
  • 分辨率: 1920 x 960
  • Ring Buffer 大小: 4 槽位
  • 像素格式: YUV420

[生产者] 初始化 IPC...
[生产者] ✓ IPC 初始化成功

[生产者] 分配 GPU 内存...
[生产者] ✓ GPU 内存分配成功 (Y: 1.79 MB, UV: 0.89 MB)

[生产者] 填充 GPU 测试数据...
[生产者] ✓ 测试数据填充完成

[生产者] 开始发布帧 (按 Ctrl-C 停止)...

帧号     发布序列号   时间戳(ms)     状态        环形缓冲
-------------------------------------------------------------
0        0            0              ✓ OK    0.0%
1        1            33             ✓ OK    25.0%
2        2            66             ✓ OK    50.0%
3        3            99             ✓ OK    75.0%
4        0            132            ✓ OK    0.0%
```

### 消费者输出

```
========================================
   共享内存消费者测试 v1.0
========================================

[消费者] 配置参数:
  • Pipeline ID: 0
  • 连接超时: 5000 ms

[消费者] 连接到 Pipeline 0...
[消费者] ✓ 连接成功 (消费者 ID: 0)

[消费者] 生产者配置:
  • 分辨率: 1920 x 960
  • 像素格式: YUV420

[消费者] 开始接收帧 (按 Ctrl-C 停止)...

帧号     帧ID         时间戳(us)       GPU指针             状态
---------------------------------------------------------------------------
0        0            0                0x7f1234567000      ✓ OK
1        1            33000            0x7f1234567000      ✓ OK
2        2            66000            0x7f1234567000      ✓ OK
3        3            99000            0x7f1234567000      ✓ OK
4        4            132000           0x7f1234567000      ✓ OK
```

## ✅ 测试成功标志

### 生产者应该看到：
- ✅ `IPC 初始化成功`
- ✅ `GPU 内存分配成功`
- ✅ 测试数据填充完成
- ✅ 每秒发布 1 帧，状态为 `✓ OK`
- ✅ 环形缓冲使用率循环变化 (0% → 25% → 50% → 75% → 0%)

### 消费者应该看到：
- ✅ `连接成功`
- ✅ 消费者 ID 分配成功（通常是 0）
- ✅ 持续接收帧，帧 ID 递增
- ✅ GPU 指针有效（非零值）
- ✅ 所有帧状态都是 `✓ OK`

## ❌ 常见问题与解决

### 问题 1: 消费者连接失败
```
[消费者ERROR] 连接失败（生产者可能未启动）
```
**解决**:
- 确保生产者已启动（先启动生产者，再启动消费者）
- 检查 Pipeline ID 一致性
- 检查 GPU 驱动: `nvidia-smi`

### 问题 2: GPU 内存不足
```
[生产者ERROR] GPU Y平面分配失败
```
**解决**:
- 检查可用 GPU 内存: `nvidia-smi`
- 关闭其他应用
- 减小分辨率（修改测试程序中的 `width` 和 `height`）

### 问题 3: CUDA 错误
```
cudaEventSynchronize failed (GPU 同步失败)
```
**解决**:
- 重启 CUDA 服务: `sudo systemctl restart nvidia-persistenced`
- 检查 CUDA 版本: `nvcc --version`

### 问题 4: 权限问题
```
Error: Cannot access /dev/shm (Permission denied)
```
**解决**:
```bash
# 检查权限
ls -la /dev/shm | grep stitch_ipc

# 如果权限问题，清理旧的共享内存
rm -f /dev/shm/stitch_ipc_*
```

## 📈 性能指标

测试程序会输出以下指标供参考：

| 指标 | 预期值 | 说明 |
|------|--------|------|
| 生产者初始化时间 | < 100ms | GPU ring buffer 分配 |
| 消费者连接时间 | < 200ms | CUDA IPC 句柄导入 |
| 帧发布周期 | 1 次/秒 | 可配置 |
| 环形缓冲利用率 | 0-100% | 循环使用 |
| GPU 数据拷贝 | 通常 < 50ms | 取决于分辨率和 GPU |

## 🔬 高级测试

### 多消费者测试
```bash
# 终端 1
./test_shm_producer 0 &

# 终端 2
./test_shm_consumer 0 &

# 终端 3
./test_shm_consumer 0 &

# 终端 4
./test_shm_consumer 0 &
```

预期: 4 个消费者都应该能接收到帧，互不影响

### 长时间稳定性测试
```bash
bash test_shm.sh 0 300   # 运行 5 分钟
```

预期: 无内存泄漏，持续稳定运行

## 📝 测试代码位置

- **生产者测试**: `/home/ling/stitch/test_shm_producer.cpp`
- **消费者测试**: `/home/ling/stitch/test_shm_consumer.cpp`
- **测试脚本**: `/home/ling/stitch/test_shm.sh`
- **IPC 库源码**: `/home/ling/stitch/components/shm/src/`

## 🎯 下一步

如果测试通过，你可以：

1. **集成到实际项目**
   - 在拼接框架中启用 IPC：修改 `resource/cam10.json`，设置 `enable_ipc_export: true`
   - 启动拼接应用: `./stitch_app resource/cam10.json`
   - 启动 AI 消费进程: `./ai_demo 0`

2. **性能优化**
   - 调整 ring buffer 大小（参数 `ipc_ring_size`）
   - 使用不同 GPU 设备测试
   - 监控 GPU 内存和带宽使用

3. **生产部署**
   - 添加错误处理逻辑
   - 集成日志系统
   - 配置监控告警

---

**测试文档版本**: v1.0  
**更新时间**: 2026-03-18
