# GPU IPC 共享内存集成指南

## 项目架构

本项目通过 GPU IPC（Inter-Process Communication）实现拼接框架与 AI 处理进程的零拷贝数据共享。

### 核心组件

1. **拼接框架（Producer）**：`stitch_app`
   - 读取相机输入 → 解码 → 拼接 → GPU IPC 导出
   - 通过 `Pipeline` 和 `AIConsumer` 管理 GPU IPC 生产端

2. **AI 消费进程（Consumer）**：`ai_demo`  
   - 独立进程，连接到拼接框架的 GPU IPC ring buffer
   - 零拷贝接收 GPU 内存中的拼接帧
   - 执行目标检测、跟踪等 AI 任务

3. **共享内存层**：`components/shm/`
   - `StitchIPCProducer`：GPU ring buffer 和 IPC 句柄管理
   - `StitchIPCConsumer`：独立进程连接接口
   - 使用 POSIX shm + CUDA IPC 实现跨进程 GPU 内存共享

## 配置与启动

### 步骤 1：修改相机配置

编辑 `resource/cam10.json`，在每个 pipeline 中启用 IPC 导出：

```json
{
  "pipeline": [
    {
      "name": "group0",
      "pipeline_id": 0,
      "enable_ipc_export": true,      // ✅ 启用 IPC
      "ipc_gpu_id": 0,                // GPU 设备 ID
      "ipc_ring_size": 4,             // Ring buffer 槽位数
      "enable": true,
      ...
    }
  ]
}
```

**关键配置字段**：
- `enable_ipc_export`: 是否激活 GPU IPC 导出（true/false）
- `ipc_gpu_id`: 使用的 GPU 设备 ID（通常为 0）
- `ipc_ring_size`: Ring buffer 槽位数（建议 4）

### 步骤 2：启动拼接框架

拼接框架会自动根据配置启用 GPU IPC 导出：

```bash
cd /home/ling/stitch/build
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH=/home/ling/stitch/build:/home/ling/stitch/install/lib:$LD_LIBRARY_PATH

./stitch_app /path/to/cam10.json &
```

**观察日志**（确保 AIConsumer 已启动）：
```
[Pipeline 0]: Creating AIConsumer for GPU IPC export
[AIConsumer]: Initializing (pipeline=0, 1920x960, gpu=0)
[AIConsumer]: GPU IPC producer initialized
```

### 步骤 3：启动 AI 消费进程

独立启动 AI 消费进程，它将自动连接到拼接框架的 ring buffer：

```bash
cd /home/ling/stitch/build
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH=/home/ling/stitch/build:/home/ling/stitch/install/lib:$LD_LIBRARY_PATH

./ai_demo 0     # 连接到 pipeline 0
# 或
./ai_demo 1     # 连接到 pipeline 1
```

## 数据流

```
┌─────────────────────────────────────────────────────────────────┐
│                      stitch_app (Producer)                        │
├─────────────────────────────────────────────────────────────────┤
│  Camera → Decode → Stitch → GPU (NV12)                          │
│                      ↓                                            │
│                  AIConsumer (GPU IPC Producer)                   │
│                      ↓                                            │
│        GPU Ring Buffer + POSIX SHM Control Plane                 │
└─────────────────────────────────────────────────────────────────┘
                          ↕  (Zero-Copy IPC)
┌─────────────────────────────────────────────────────────────────┐
│                   ai_demo (Independ Consumer)                     │
├─────────────────────────────────────────────────────────────────┤
│  StitchIPCConsumer → GPU ring read →  Detection/Tracking → Output│
└─────────────────────────────────────────────────────────────────┘
```

## 内存布局

### Ring Buffer 结构

- **槽位数**: `ipc_ring_size` (默认 4)
- **每帧大小**: width × height × 1.5 字节 (NV12 格式)
  - Y 平面: width × height
  - UV 平面: width × height / 2
- **例**: 1920×960 @ NV12 ≈ 2.76 MB/帧,  4 槽位 ≈ 11 MB 总计

### 控制平面 (POSIX SHM)

- **位置**: `/dev/shm/stitch_ipc_ctrl_{pipeline_id}`
- **大小**: ~4 KB (包含元数据、消费者状态表)
- **数据**: 帧序号、时间戳、准备标志、活跃消费者列表

## 故障排查

### 问题 1：AIConsumer 初始化失败

**症状**：
```
[ERROR] Failed to initialize GPU IPC producer
```

**诊断**：
```bash
nvidia-smi  # 检查 GPU 内存是否充足
dmesg | grep cuda  # 查看 CUDA 错误日志
```

**解决**：
- 增加可用 GPU 内存（关闭其他 GPU 应用）
- 减小 ring buffer 槽位数 (`ipc_ring_size`)
- 检查配置的 `ipc_gpu_id` 是否有效

### 问题 2：ai_demo 连接失败

**症状**：
```
[ERROR] Failed to get IPC mem handle[0]: invalid resource handle
```

**原因**：AIConsumer 未启动或 GPU IPC 句柄尚未导出

**解决**：
1. 确保 stitch_app 配置中启用了`enable_ipc_export: true`
2. 等待 AIConsumer 初始化完成（记录中出现 "GPU IPC producer initialized"）
3. 检查两个进程是否使用同一 GPU (`ipc_gpu_id`)

### 问题 3：帧丢失或延迟高

**症状**：
```
[WARN] Ring buffer full (frame_id=27, min_consumer_seq=0, ring_size=4)
```

**原因**：消费者处理帧的速度慢于生产者

**解决**：
- 增大 ring buffer 槽位数
- 优化消费端处理性能
- 检查 GPU 内存带宽是否饱和

## 性能指标

### 典型配置
- **帧率**: 30 FPS
- **延迟**: < 100 ms (端到端，包括处理)
- **GPU 内存**: ~50-100 MB (4KB control + ring buffer)
- **CPU 开销**: < 5% (IPC 通信)

### 优化建议
1. **批量处理**：缓存多帧后批量处理，而非逐帧
2. **异步通知**：使用 GPU 事件而非轮询 (需要 NVIDIA GPU 支持)
3. **NUMA感知**：在适当的 NUMA node 上分配内存 (如果适用)

## 核心代码位置

### 配置加载
- `core/config/include/config.h` - PipelineConfig 结构体
- `core/config/src/config.cpp` - loadPipelineConfig() 函数

### 生产端
- `camera_manager/src/Pipeline.cpp` - AIConsumer 创建逻辑
- `camera_manager/src/AIConsumer.cpp` - 拼接帧到 IPC 发布

### 消费端
- `components/shm/src/stitch_ipc_consumer.cpp` - Ring buffer 连接与读取
- `ai_process/ai_consumer_demo.cpp` - 完整使用示例

### IPC 实现
- `components/shm/src/stitch_ipc_producer.cpp` - GPU ring buffer & IPC 句柄管理
- `components/shm/include/stitch_ipc_producer.h` - API 定义

## 编译与链接

确保以下文件已包含在编译中：

```cmake
# camera_manager/CMakeLists.txt
add_library(camera_manager STATIC
  ...
  src/AIConsumer.cpp
)

target_include_directories(camera_manager PRIVATE
  ...
  ${CMAKE_CURRENT_SOURCE_DIR}/../components/shm/include
)

target_link_libraries(camera_manager PRIVATE
  ...
  stitch_ipc
)
```

## 常见用例

### 用例 1：实时目标检测

```cpp
// ai_consumer_demo.cpp 中的示例
while (running) {
    FrameMetadata meta;
    if  (consumer.fetch_latest_frame(meta, 100) == 0) {
        // 直接在 GPU 上处理 meta.gpu_ptr
        run_yolo_detection(meta.gpu_ptr, meta.width, meta.height);
    }
}
```

### 用例 2：多消费者

```bash
# 终端 1：拼接框架
./stitch_app /path/to/cam10.json


# 终端 2：目标检测
./ai_demo 0 --mode detection

# 终端 3：人体追踪
./ai_demo 0 --mode tracking

# 终端 4：OCR/文字识别
./ai_demo 0 --mode ocr
```

所有 3 个消费者共享同一 ring buffer，零额外 GPU 内存开销。

## 相关文档

- [GPU IPC 架构详解](ARCHITECTURE_GPU_SHM_DIVISION.md)
- [多消费者支持](components/shm/MULTI_CONSUMER_UPGRADE.md)
- [完整集成指南](components/shm/INTEGRATION_GUIDE.md)
- [快速开始](components/shm/QUICK_START.md)

---

**最后更新**: 2026-03-17  
**维护者**: AI & IPC Team
