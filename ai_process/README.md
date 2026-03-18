# AI 消费者演示程序

这是一个独立的 AI 进程示例，演示如何通过 GPU IPC 连接到拼接进程并接收拼接帧数据。

## 功能特性

✅ **GPU IPC 消费者** - 通过CUDA IPC从拼接进程接收帧  
✅ **实时显示** - 显示每帧的信息（分辨率、时间戳、GPU指针等）  
✅ **目标检测模拟** - 演示如何在接收的帧上运行推理  
✅ **统计信息** - 实时统计帧数、平均处理时间、帧率等  
✅ **心跳管理** - 定期更新心跳让生产者知道消费者存活状态  

## 编译

### 方法 1：集成编译（推荐）

```bash
cd /home/ling/stitch
mkdir -p build && cd build
cmake ..
make -j$(nproc)
```

编译成功后，`ai_demo` 会生成在 `build/` 目录中。

### 方法 2：独立编译

```bash
cd /home/ling/stitch/ai_process
g++ -std=c++17 \
    -I../components/shm/include \
    -L../build/components/shm \
    ai_consumer_demo.cpp -o ai_demo \
    -lstitch_ipc -lcudart -lpthread -lrt
```

## 运行

### 方式 1：连接到 Pipeline 0

```bash
cd /home/ling/stitch/build
export LD_LIBRARY_PATH=./components/shm:$LD_LIBRARY_PATH

./ai_demo 0
```

参数解释：
- `0` - pipeline ID（拼接进程中配置的 pipeline_id）

### 方式 2：启动拼接进程再启动 AI 进程

**终端 1 - 启动拼接进程：**
```bash
cd /home/ling/stitch
./build/stitch_app resource/cam10.json
```

**终端 2 - 启动 AI 消费进程：**
```bash
cd /home/ling/stitch/build
export LD_LIBRARY_PATH=./components/shm:$LD_LIBRARY_PATH

./ai_demo 0  # 连接到 pipeline 0
```

### 方式 3：多消费者并发

支持最多 4 个独立 AI 进程同时连接到同一拼接进程：

**终端 2：**
```bash
./ai_demo 0
```

**终端 3：**
```bash
./ai_demo 0
```

**终端 4：**
```bash
./ai_demo 0
```

每个进程会分配不同的 consumer ID (0-3)，独立接收帧数据。

## 输出示例

```
========================================
  AI 消费者演示程序
  连接到 Pipeline 0
========================================

[AI] 连接到拼接进程...
[AI] ✓ 连接成功！ 消费者 ID=0

[AI] 管道配置：
  • 分辨率: 1920 x 960
  • 像素格式: YUV420

[AI] 开始接收帧...
========================================

[AI] 帧 #1 -- ID=1, 分辨率=1920x960, stride_y=1920, stride_uv=1920, pts=0.00 ms, gpu_ptr=0x7ffff0000000
  └─ [检测] 检测到 2 个目标
[AI] 帧 #2 -- ID=2, 分辨率=1920x960, stride_y=1920, stride_uv=1920, pts=50.12 ms, gpu_ptr=0x7ffff0000000
  └─ [检测] 检测到 3 个目标
[AI] 帧 #3 -- ID=3, 分辨率=1920x960, stride_y=1920, stride_uv=1920, pts=100.45 ms, gpu_ptr=0x7ffff0000000
  └─ [检测] 检测到 1 个目标

...

[统计] 已处理 100 帧
       总检测数: 285
       平均处理时间: 2.34 ms
       生产者存活: 是

========================================
  统计总结
========================================
总帧数: 500
总检测数: 1425
平均检测数/帧: 2.85
平均处理时间: 2.15 ms
运行时长: 25.30 秒
平均帧率: 19.76 fps

[AI] 断开连接...
[AI] ✓ 程序退出
```

## 配置要求

### 1. 启用拼接进程的 IPC 导出

确保 `resource/cam10.json` 中包含：

```json
{
    "pipelines": [{
        "name": "group0",
        "pipeline_id": 0,
        "enable": true,
        "enable_ai_ipc": true               // ← 必须启用此选项
    }]
}
```

### 2. 验证环境变量

```bash
export LD_LIBRARY_PATH=/home/ling/stitch/build/components/shm:$LD_LIBRARY_PATH
```

## 代码结构

| 函数 | 功能 |
|------|------|
| `main()` | 程序入口，连接并循环消费帧 |
| `signal_handler()` | 处理 Ctrl+C 优雅退出 |
| `simulate_detection()` | 模拟目标检测处理 |
| `print_frame_info()` | 显示帧信息 |
| `ns_to_ms()` | 时间戳转换工具 |

## 实现细节

### 连接流程
```cpp
StitchIPCConsumer consumer;
consumer.connect(pipeline_id, 5000, &consumer_id);
// 消费者被分配 ID (0-3)，最多 4 个并发消费者
```

### 接收帧
```cpp
FrameMetadata meta;
consumer.fetch_latest_frame(meta, 100);  // 100ms 超时
// meta.gpu_ptr 指向 GPU 显存中的帧数据
// 直接用于 CUDA kernel 处理，零拷贝
```

### 心跳更新
```cpp
consumer.update_heartbeat();
// 让生产者知道该消费者还活着
// 心跳超时会被清理，空出消费者 slot 给新消费者
```

## 性能指标

| 指标 | 说明 |
|------|------|
| **帧大小** | ~67.4 MB (1920×960 NV12) |
| **吞吐量** | 1.3 GB/s @ 20 fps |
| **延迟** | < 1 ms (GPU→GPU) |
| **消费者数** | 最多 4 个并发 |
| **零拷贝** | ✓ 完全支持 |

## 故障排查

### 连接失败

```
[ERROR] 连接失败，返回码=-1
[提示] 确保拼接进程已启动并启用了 IPC 导出
```

**解决：**
1. 检查拼接进程是否在运行：`ps aux | grep stitch_app`
2. 确认 JSON 配置中启用了 `enable_ai_ipc: true`
3. 检查 pipeline_id 是否匹配

### 库找不到

```
error: libstitch_ipc.so.1: cannot open shared object file
```

**解决：**
```bash
export LD_LIBRARY_PATH=/home/ling/stitch/build/components/shm:$LD_LIBRARY_PATH
```

### 无法获取帧

```
[AI] 等待新帧... (超时计数=10)
```

**确认：**
1. 拼接进程正在处理数据
2. 帧数据确实在被发布
3. Consumer 心跳在定期更新

## 扩展建议

在实际应用中，可以将 `simulate_detection()` 替换为真实推理：

```cpp
// 使用 TensorRT/ONNX Runtime/PyTorch
// 1. 在 CUDA kernel 中预处理帧
cudaPreprocessKernel<<<...>>>(meta.gpu_ptr, ...);

// 2. 调用推理模型
model->infer(gpu_buffer, &results);

// 3. 后处理并返回检测结果
cudaPostprocessKernel<<<...>>>(results);
```

## 许可证

MIT License

## 联系方式

如有问题，请参考 [INTEGRATION_GUIDE.md](../components/shm/INTEGRATION_GUIDE.md)
