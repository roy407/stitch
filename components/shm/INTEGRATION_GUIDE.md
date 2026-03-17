# GPU 数据面 + CPU 控制面 IPC 设计文档

## 概述

本文档详细说明如何在你的拼接项目中集成 **最优的跨进程数据传递方案**：
- **数据面**：GPU 内存（CUDA IPC），大流量不离开 GPU
- **控制面**：POSIX 共享内存，元数据和同步消息

## 核心设计

### 为什么分离数据面和控制面

| 指标 | 数据面（GPU 帧） | 控制面（元数据） |
|-----|-----------------|-----------------|
| 大小 | 67.4 MB / 帧（group0）| < 1 KB / 帧 |
| 传输方式 | CUDA IPC（直接显存访问）| POSIX shm（CPU 映射） |
| 目的 | 最小延迟、最大吞吐 | 帧同步、进程协调 |
| 更新频率 | ~20-30 Hz | 同步 |

### 数据流时序图

```
TIME AXIS →

生产者进程（拼接）：
┌─────────────────────────────────────────────────────────────┐
│ [Frame N]    [Frame N+1]    [Frame N+2]    [Frame N+3]      │
│    ↓             ↓               ↓              ↓             │
│ GPU COPY    GPU COPY       GPU COPY        GPU COPY        │
│ (slot 0)    (slot 1)       (slot 2)        (slot 3)        │
│    ↓             ↓               ↓              ↓             │
│ CUDA Event  CUDA Event     CUDA Event      CUDA Event      │
│ RECORD      RECORD         RECORD          RECORD          │
│    ↓             ↓               ↓              ↓             │
│ Update Meta Update Meta    Update Meta     Update Meta     │
│ Publish Seq Publish Seq    Publish Seq     Publish Seq     │
│    ↓             ↓               ↓              ↓             │
│ SEQ=1       SEQ=2          SEQ=3           SEQ=4           │
│    ↓             ↓               ↓              ↓             │
│POSIX SHM ──────────────────────────────────────────────→   │
│    │             │               │              │             │
│    └─────────────┼───────────────┼──────────────┘             │
│                  │               │                             │
消费者进程（检测）   │               │                             │
│    │ fetch_latest_frame()        │                             │
│    ├─→ read latest_seq (=4)      │                             │
│    ├─→ get slot[3]              │                             │
│    ├─→ wait GPU event[3]        │                             │
│    ├─→ import GPU ptr[3]        │                             │
│    └─→ [获取 Frame N+3]            │                             │
│        在 GPU 上推理              │                             │
│        ...                       │                             │
│                  └─────────────────────→ [Frame N+1 被覆盖]   │
```

### 环形队列设计

```
ring_size = 4（推荐）：

slot 0: frame_id=1000, ready=1, publish_seq=1
slot 1: frame_id=1001, ready=1, publish_seq=2
slot 2: frame_id=1002, ready=1, publish_seq=3
slot 3: frame_id=1003, ready=1, publish_seq=4 ← latest_slot
  ↓ (next frame overwrites oldest)
slot 0: frame_id=1004, ready=0 (writing...)
```

## 控制块字段详解

### 1. 全局头部（ControlBlockHeader）

| 字段 | 类型 | 说明 |
|-----|------|------|
| magic | uint32 | 0x5449504B (STIPK) 用于一致性检查 |
| version | uint32 | 协议版本（目前=1） |
| pipeline_id | uint32 | pipeline 标识符 |
| gpu_device_id | uint32 | GPU 设备号 |
| frame_width | uint32 | 拼接图宽度 |
| frame_height | uint32 | 拼接图高度 |
| pixel_format | uint32 | 0=YUV420, 1=YUV420P |
| ring_size | uint32 | ring buffer 总槽位数 |
| producer_pid | pid_t | 生产者进程 PID |
| producer_heartbeat_ns | uint64 | 生产者最后更新时间戳（ns） |

### 2. 发布状态（GlobalState）

| 字段 | 类型 | 含义 |
|-----|------|------|
| latest_publish_seq | volatile uint64 | 最新发布序号（单调递增） |
| latest_slot_id | volatile uint32 | 最新发布的 slot 号 |
| total_frames_published | volatile uint32 | 累计发布帧数 |
| total_frames_dropped | volatile uint32 | 累计丢弃帧数 |

### 3. 单个槽位元数据（SlotMetadata）

| 字段 | 类型 | 含义 |
|-----|------|------|
| slot_id | uint32 | [0, ring_size) |
| frame_id | uint64 | 全局帧号 |
| pts | uint64 | PTS（微秒） |
| stride_y / stride_uv | uint32 | GPU 内存行跨度 |
| ready_flag | volatile uint32 | 1=可读，0=正在写 |
| publish_seq | uint64 | 该帧的发布序号 |
| gpu_mem_handle | cudaIpcMemHandle_t | IPC 内存句柄 |
| gpu_event_handle | cudaIpcEventHandle_t | IPC 事件句柄 |

**注意**：`ready_flag` 是最后才设置，确保消费者看到的是完整数据。

## 发布流程（生产者）

```cpp
// 伪代码：StitchIPCProducer::publish_frame()

uint32_t slot = frame_id % ring_size;

// Step 1: 清除就绪标记
slots[slot].ready_flag = 0;
memory_barrier();

// Step 2: 在 GPU stream 上拷贝 Y/UV 数据
cudaMemcpy2DAsync(gpu_ring_y[slot], ..., stream);
cudaMemcpy2DAsync(gpu_ring_uv[slot], ..., stream);

// Step 3: 在 stream 上记录 event（标记此 slot 数据完成）
cudaEventRecord(gpu_events[slot], stream);

// Step 4: 同步 stream（确保拷贝完成）
cudaStreamSynchronize(stream);

// Step 5: 更新元数据（不涉及 GPU）
slots[slot].frame_id = frame_id;
slots[slot].pts = pts;
slots[slot].timestamp_ns = now_ns;

// Step 6: 发布序号（原子操作）
uint64_t new_seq = atomic_increment(&latest_publish_seq);
slots[slot].publish_seq = new_seq;

// Step 7: 内存屏障，然后标记就绪
memory_barrier();
slots[slot].ready_flag = 1;

// Step 8: 更新全局最新 slot
latest_slot_id = slot;

// Step 9: 更新生产者心跳
producer_heartbeat_ns = now_ns;
```

**关键点**：
1. GPU 操作（拷贝、event record）先完成
2. 元数据更新（frame_id、pts）其次
3. 发布序号递增（实际发布发生）
4. 最后设置 ready_flag（消费者看到的"开始信号"）

## 消费拉取流程（消费者）

```cpp
// 伪代码：StitchIPCConsumer::fetch_latest_frame()

// Step 1: 轮询最新序号变化
latest_seq = volatile_read(&shm->latest_publish_seq);
if (latest_seq <= last_read_seq) {
    // 无新帧
    return TIMEOUT;
}

// Step 2: 获取对应的 slot
slot_id = shm->latest_slot_id;
slot = &shm->slots[slot_id];

// Step 3: 等待该 slot 的 GPU event 完成
// 这确保生产者的 GPU 拷贝已完成
cudaEventSynchronize(imported_events[slot_id]);

// Step 4: 读取元数据
meta.frame_id = slot->frame_id;
meta.pts = slot->pts;
meta.gpu_ptr = imported_gpu_ptrs_y[slot_id];
meta.width = shm->header.frame_width;
meta.height = shm->header.frame_height;

// Step 5: 更新消费者读状态
last_read_seq = slot->publish_seq;
consumer_heartbeat_ns = now_ns;

return SUCCESS;
```

**关键点**：
1. 不需要检查 ready_flag（seq 变化已经暗示数据就绪）
2. 等待 GPU event 是"硬同步点"，确保数据在 GPU 上可用
3. 直接用 imported_gpu_ptrs[slot] 指针做后续计算，无需 CPU 中间环节

## 错误处理与恢复

### 1. 生产者崩溃

消费者检测方式：
```cpp
bool is_producer_alive(timeout_ms) {
    elapsed_ns = now_ns - producer_heartbeat_ns;
    return elapsed_ns < timeout_ms * 1e6;
}
```

处理：
- 消费者监控 producer_heartbeat，若超时则退出
- POSIX shm 仍保留（便于排障），可人工清理

### 2. 消费者滞后

场景：消费者处理慢，导致落后很多帧

策略（推荐"保最新"）：
```cpp
// 消费者只关心最新帧，不关心中间帧
while (fetch_latest_frame(...) == SUCCESS) {
    // 自动丢弃旧帧，处理最新的
    infer(...);  // 可能比较快的处理
}
```

优点：
- 实时性最好，适合检测/跟踪（不需要 0 丢帧）
- 不产生阻塞

### 3. Ring buffer 溢出

因为环形队列只有 N 个槽位（通常 4-8），若消费者远慢于生产者：

处理：
- 最旧的帧被新时间戳的帧覆盖
- 计数器 total_frames_dropped 增加
- 消费者监控这个计数，检测自己是否太慢

## 集成步骤

### Step 1: 编译

在你的 CMakeLists.txt（components/shm/CMakeLists.txt）中：

```cmake
# 添加 CUDA 支持
find_package(CUDAToolkit REQUIRED)

# 源文件
set(SHM_SOURCES
    src/stitch_ipc_producer.cpp
    src/stitch_ipc_consumer.cpp
)

add_library(stitch_ipc ${SHM_SOURCES})
target_link_libraries(stitch_ipc PRIVATE CUDA::cudart rt)
target_include_directories(stitch_ipc PUBLIC include)
```

### Step 2: 在拼接进程中启用（Pipeline.cpp）

```cpp
// 在 Pipeline 构造函数末尾

#ifdef ENABLE_IPC_EXPORT
AIConsumer* ai_consumer = new AIConsumer();
if (ai_consumer->init(p.pipeline_id, 0,  // GPU 0
                      output_width, p.default_height) == 0) {
    ai_consumer->setChannel(stitch->getChannel2Show());
    m_consumerTask.push_back(ai_consumer);
    LOG_INFO("AIConsumer enabled for pipeline %u", p.pipeline_id);
}
#endif
```

### Step 3: AI 进程独立启动

```bash
# 启动拼接进程
./stitch_app --config resource/cam10.json &

# 启动 AI 进程（单独）
./ai_process --pipeline 0 --model yolo.pt &
```

## 调试与监控

### 1. 检查 shm 状态

```bash
# 列出所有 POSIX shm
ls -la /dev/shm/ | grep stitch_ipc

# 查看大小
stat /dev/shm/stitch_ipc_ctrl_0
```

### 2. 日志输出

```cpp
// 生产者
printf("Published: frame_id=%llu, seq=%llu, slot=%u\n",
       frame_id, latest_seq, slot_id);

// 消费者
printf("Fetched: frame_id=%llu, GPU_ptr=%p\n",
       meta.frame_id, meta.gpu_ptr);
```

### 3. 性能指标

```cpp
// 消费者端计算时延
uint64_t capture_to_display_ns = 
    (consumer_fetch_time_ns - producer_publish_time_ns);
printf("E2E latency: %.2f ms\n", capture_to_display_ns / 1e6);
```

## 常见问题

### Q1: 为什么不直接用 cudaMemcpy 让消费者拉数据？

**理由**：
1. cudaMemcpy 需要 GPU 指针持续有效，但生产者的循环缓冲会覆盖
2. 无法保证消费者进程的 CUDA context 与生产者同步
3. CUDA IPC 设计就是为了这种场景

### Q2: 支持多个消费者吗？

**目前**：支持单消费者（简化设计）

**若要多消费者**：
1. 扩展 `ConsumerState` 数组（而不是单个 struct）
2. 每个消费者维护自己的 `last_read_seq`
3. 生产者永远不清理，让最慢消费者决定何时丢帧

**改动量**：~200 行代码

### Q3: 如果 ring_size 太小怎么办？

**症状**：消费者频繁收到重复帧，甚至丢帧

**调整**：
```cpp
// 在 AIConsumer::init() 中改大
ipc_producer->init(pipeline_id, gpu_id, width, height,
                   PixelFormat::YUV420, 8);  // 改为 8
```

**权衡**：
- ring_size=4: GPU 显存 ~270 MB（group0）✓ 硬实时
- ring_size=8: GPU 显存 ~540 MB ✓ 缓冲更好

## 后续优化

### 1. 使用 CUDA graphs（如果推理稳定）

```cpp
// 预录制 CUDA 图，减少 kernel launch 开销
cudaGraphCreate(&graph, ...);
// ...
cudaGraphLaunch(instance, stream);
```

### 2. NVLink（多 GPU）

若有多个 GPU，配置 P2P：
```cpp
cudaIpcOpenMemHandle(..., cudaIpcMemLazyEnablePeerAccess);
```

### 3. 无锁队列（若要多消费者）

当前用 volatile + memory barrier；对于多消费者可升级到 lock-free queue。

---

**总结**：  
这套方案让你的检测/跟踪进程能以 GPU native 速度拿到拼接帧，  
同时通过 POSIX shm 的轻量级协调避免任何大数据走 CPU 总线。  
适合生产环境直接部署。
