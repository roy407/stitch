# GPU 共享内存系统 - 错误诊断与修复

## 🔴 问题分析

### 现象1: "Ring buffer full (frame_id=7, min_consumer_seq=0, ring_size=4)"

**原因**: 
- 生产者已发布 7 帧，但消费者仍在 seq=0（未读任何帧）
- 4 个环形缓冲 slot（0,1,2,3）已全部占满
- 生产者被迫覆盖旧数据

**根本原因**: 
消费者 (ai_demo) 从未成功连接或读取任何数据 → 进度指针 min_consumer_seq 一直停留在 0

---

### 现象2: "Failed to copy UV plane: invalid argument"

**错误代码路径**:
```
AIConsumer -> ipc_producer_->publish_frame(gpu_y, gpu_uv, ...)
          -> stitch_ipc_producer.cpp line 347-350
          -> cudaMemcpyAsync() 返回 "invalid argument"
```

**可能原因**（按概率排序）:

1. **❌ gpu_frame_uv 为 nullptr** （最可能）
   - AIConsumer 接收的帧数据不完整
   - frame.m_data->data[1] (UV 平面) 为 nullptr
   - 现有代码**没有检查**这种情况

2. **❌ 帧大小不匹配**
   - AI 分辨率: **30720 × 2160** (非常大!)
   - Y 平面: 30720 × 2160 = 66.3 MB
   - UV 平面: 30720 × 2160 / 2 = 33.2 MB
   - 总计 4 slots: ~380 MB
   - GPU 内存可能不足导致分配失败

3. **❌ Stride 处理错误** （次可能）
   - 代码接收 stride_y 和 stride_uv 参数
   - 但使用 cudaMemcpyAsync (线性复制)，而不是 cudaMemcpy2DAsync
   - 如果帧有 stride 填充（行对齐），会复制错误数据

---

### 现象3: 消费者收不到任何帧

**原因**: 
- 生产者的 publish_frame() 调用失败（返回 -1）
- 没有帧被成功写入共享内存
- 消费者一直在等待... (超时计数不断增加)

```
Generated frame to shared memory → ❌ Failed to copy UV plane → 帧被丢弃
                                                                  ↓
消费者: fetch_latest_frame() → 没有新帧 → fetch_latest_frame() → 等待...
```

---

## 🔧 立即修复方案

### 修复 1: 添加 nullptr 检查 (最重要)

**文件**: [components/shm/src/stitch_ipc_producer.cpp](components/shm/src/stitch_ipc_producer.cpp)

**位置**: publish_frame() 函数开头（第 287 行后）

添加以下检查：

```cpp
int StitchIPCProducer::publish_frame(uint8_t* gpu_frame_y, uint8_t* gpu_frame_uv,
                                     uint32_t stride_y, uint32_t stride_uv,
                                     uint64_t frame_id, uint64_t pts) {
    if (!initialized_) {
        LOG_ERROR("Not initialized");
        return -1;
    }
    
    // 【新增】添加指针验证
    if (!gpu_frame_y || !gpu_frame_uv) {
        LOG_ERROR("Invalid frame pointers: gpu_frame_y=%p, gpu_frame_uv=%p", 
                  gpu_frame_y, gpu_frame_uv);
        return -1;
    }
    
    // 【新增】验证大小
    if (frame_size_y_ == 0 || frame_size_uv_ == 0) {
        LOG_ERROR("Invalid frame sizes: Y=%zu, UV=%zu", 
                  frame_size_y_, frame_size_uv_);
        return -1;
    }
    
    // 【新增】诊断日志（帮助排查 stride 问题）
    if ((frame_id % 100) == 0) {  // 每 100 帧输出一次，避免日志过多
        LOG_INFO("publish_frame: id=%" PRIu64 " | Y:(ptr=%p, size=%zu, stride=%u) | "
                 "UV:(ptr=%p, size=%zu, stride=%u)", 
                 frame_id, gpu_frame_y, frame_size_y_, stride_y,
                 gpu_frame_uv, frame_size_uv_, stride_uv);
    }
    
    // ... 后续代码保持不变 ...
```

---

### 修复 2: 处理 Stride（可选但推荐）

如果帧数据有 stride 填充，应该使用 cudaMemcpy2DAsync：

```cpp
    // 替换现有的 cudaMemcpyAsync 调用
    // 【原代码】
    // err = cudaMemcpyAsync(
    //     gpu_ring_y[slot_id],
    //     gpu_frame_y,
    //     frame_size_y_,
    //     cudaMemcpyDeviceToDevice, 
    //     gpu_stream);

    // 【改进后】使用 2D 拷贝，正确处理 stride
    size_t y_width = frame_width_;  // 实际像素宽度
    size_t y_height = frame_height_;
    err = cudaMemcpy2DAsync(
        gpu_ring_y[slot_id],      // 目标
        frame_width_,             // 目标行距（无填充）
        gpu_frame_y,              // 源
        stride_y,                 // 源行距（可能有填充）
        y_width,                  // 每行字节数
        y_height,                 // 行数
        cudaMemcpyDeviceToDevice,
        gpu_stream);
    
    if (err != cudaSuccess) {
        LOG_ERROR("Failed to copy Y plane: %s [w=%zu, h=%zu, src_stride=%u]", 
                  cudaGetErrorString(err), y_width, y_height, stride_y);
        return -1;
    }

    // UV 平面（宽度和高度都是 1/2）
    size_t uv_width = frame_width_;   // UV 的宽度仍是 frame_width（YUV420 的 UV 交错排列）
    size_t uv_height = frame_height_ / 2;
    err = cudaMemcpy2DAsync(
        gpu_ring_uv[slot_id],
        uv_width,
        gpu_frame_uv,
        stride_uv,
        uv_width,
        uv_height,
        cudaMemcpyDeviceToDevice,
        gpu_stream);
    
    if (err != cudaSuccess) {
        LOG_ERROR("Failed to copy UV plane: %s [w=%zu, h=%zu, src_stride=%u]", 
                  cudaGetErrorString(err), uv_width, uv_height, stride_uv);
        return -1;
    }
```

---

### 修复 3: AIConsumer 侧的改进

**文件**: [camera_manager/src/AIConsumer.cpp](camera_manager/src/AIConsumer.cpp)

在 publish_frame 调用前添加检查（第 96-105 行前）:

```cpp
    // 【新增】验证帧数据完整性
    if (!frame.m_data->data[0] || !frame.m_data->data[1]) {
        LOG_WARN("AIConsumer: Frame data incomplete - Y:%p, UV:%p", 
                frame.m_data->data[0], frame.m_data->data[1]);
        return;  // 跳过此帧
    }
    
    uint8_t* gpu_y = frame.m_data->data[0];
    uint8_t* gpu_uv = frame.m_data->data[1];
    uint32_t stride_y = frame.m_data->linesize[0];
    uint32_t stride_uv = frame.m_data->linesize[1];
    uint64_t timestamp_ns = frame.m_timestamp;
    
    // 【新增】诊断输出
    if (frame_id_ % 50 == 0) {  // 每 50 帧输出一次
        LOG_INFO("AIConsumer: Frame info - size:%ux%u, stride_y:%u, stride_uv:%u, "
                "pts:%" PRIu64, frame_width_, frame_height_, stride_y, stride_uv, timestamp_ns);
    }
```

---

## 📊 诊断数据

### AI 管道配置（来自终端输出）
```
分辨率: 30720 × 2160 像素
格式: YUV420
Y 平面每帧: 66.3 MB
UV 平面每帧: 33.2 MB
总计 (4 slots): ~380 MB
```

### 错误时序
```
frame_id=0-6: ✅ 发布（可能成功，可能部分成功）
frame_id=7: ❌ Failed to copy UV plane
            → Ring buffer 满（消费者 seq=0，未读任何帧）
            → 消费者处于"等待新帧"状态
```

---

## 🧪 临时诊断脚本

创建此脚本以获取更多诊断信息：

```bash
#!/bin/bash
# 在实际运行前先编译一个诊断版本
cd /home/ling/stitch/build

# 清理并重新编译（添加了诊断代码）
cmake ..
make clean
make stitch_app -j4

# 获取 GPU 内存信息
nvidia-smi -q -d MEMORY
echo "---"

# 运行 AI pipeline 并捕获日志
./stitch_app -p /path/to/config.json 2>&1 | tee ai_run.log

# 从日志中提取关键信息
echo ""
echo "=== 关键错误 ==="
grep -E "invalid argument|Failed to copy|Ring buffer full|gpu_frame_y|gpu_frame_uv" ai_run.log
```

---

## ✅ 完整修复步骤

### 步骤 1: 修改 stitch_ipc_producer.cpp

在 `publish_frame()` 函数开头添加验证代码（见"修复 1"）

### 步骤 2: 修改 AIConsumer.cpp

在 publish_frame 调用前添加验证（见"修复 3"）

### 步骤 3: 重新编译

```bash
cd /home/ling/stitch/build
cmake ..
make clean
make -j4  # 编译整个项目
```

### 步骤 4: 验证

运行 AI pipeline 并检查：
- 是否仍有 "invalid argument" 错误
- 诊断日志中的帧指针值是否为有效地址
- 消费者是否开始接收帧

---

## 📋 快速检查清单

在应用第一个修复后，使用此检查清单：

- [ ] 代码编译成功（无新错误）
- [ ] 运行时诊断日志显示有效的帧指针（非 nullptr）
- [ ] Frame stride 与预期匹配
- [ ] GPU 内存充足（nvidia-smi 显示可用内存 > 380MB）
- [ ] AI pipeline 开始接收帧（不再显示"等待新帧"超时）
- [ ] Ring buffer 不再满

---

## 🎯 预期效果

### 修复前
```
[WARN]  Ring buffer full (frame_id=7, ...)
[ERROR] Failed to copy UV plane: invalid argument
[AI] 等待新帧... (超时计数=20)
总帧数: 0
```

### 修复后
```
[INFO] Allocated GPU ring: 4 slots, Y=63.0 MB each, UV=31.5 MB each
[INFO] publish_frame: id=0 | Y:(ptr=0x123..., size=66355200, stride=30720) | UV:(ptr=0x456..., size=33177600, stride=30720)
[INFO] Consumer registered: id=0, pid=..., seq=0
[AI] 已接收帧 0...
[AI] 已接收帧 1...
总帧数: 123
总检测数: 456
```

---

## 💡 为什么会发生这个错误

| 代码问题 | 影响 |
|---------|------|
| 缺少 nullptr 检查 | 传入无效指针时不会提前返回，导致 CUDA 错误 |
| 忽视 stride 参数 | 帧数据如果有行填充，会复制错误的像素数据 |
| 大分辨率未预检查 | 380MB 占用可能超过 GPU 可用内存 |
| 诊断日志不足 | 问题发生时无法快速定位原因 |

---

**建议**: 从修复 1 开始（添加 nullptr 检查），这是最影响最小、收益最大的修改。
