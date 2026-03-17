# 🗺️ GPU CUDA IPC vs CPU SHM - 代码导航图

## 📍 快速定位

### 🎯 GPU CUDA IPC 相关代码

| 功能 | 文件 | 行号 | 方法/函数 |
|-----|-----|------|----------|
| **分配 GPU 显存** | stitch_ipc_producer.cpp | ~195-230 | `allocate_gpu_ring()` |
| **导出 IPC 句柄** | stitch_ipc_producer.cpp | ~253-280 | `export_gpu_handles_to_shm()` |
| **发布帧数据** | stitch_ipc_producer.cpp | ~282-395 | `publish_frame()` |
| **GPU 内存拷贝** | stitch_ipc_producer.cpp | ~320-345 | `cudaMemcpy2DAsync()` 调用处 |
| **GPU 事件同步** | stitch_ipc_producer.cpp | ~345-365 | `cudaEventRecord/Synchronize()` 调用处 |
| **导入 IPC 句柄** | stitch_ipc_consumer.cpp | ~150-220 | `connect()` 中 GPU 部分 |
| **获取 GPU 帧** | stitch_ipc_consumer.cpp | ~250-310 | `fetch_latest_frame()` 中 GPU 部分 |

### 🎯 CPU POSIX SHM 相关代码

| 功能 | 文件 | 行号 | 方法/函数 |
|-----|-----|------|----------|
| **创建 SHM** | stitch_ipc_producer.cpp | ~112-180 | `create_and_attach_shm()` |
| **销毁 SHM** | stitch_ipc_producer.cpp | ~182-195 | `destroy_shm()` |
| **更新元数据** | stitch_ipc_producer.cpp | ~365-395 | `publish_frame()` 中 SHM 部分 |
| **消费者进度追踪** | stitch_ipc_producer.cpp | ~418-460 | `update_min_consumer_seq()` |
| **清理死消费者** | stitch_ipc_producer.cpp | ~462-495 | `cleanup_dead_consumers()` |
| **消费者注册** | stitch_ipc_consumer.cpp | ~150-240 | `connect()` 中 SHM 部分 |
| **报告进度** | stitch_ipc_consumer.cpp | ~290-310 | `fetch_latest_frame()` 中 SHM 部分 |
| **心跳更新** | stitch_ipc_consumer.cpp | ~370-390 | `update_heartbeat()` |

---

## 📋 详细代码追踪

### 🚀 场景 1: 生产者如何发布一帧

```
入口点：
  AIConsumer::run() 
    └─ ipc_producer->publish_frame(gpu_y, gpu_uv, ...)
       └─ StitchIPCProducer::publish_frame()

代码流：
  1️⃣ 检查 Ring Buffer 空间（基于 SHM 中的 min_consumer_seq）
     位置：stitch_ipc_producer.cpp, 行 ~295-310
     关键代码：
     ```cpp
     uint64_t min_seq = shm_ctrl->min_consumer_seq;  // ← 从 SHM 读
     uint64_t max_usable_id = min_seq + ring_size_;
     if (frame_id >= max_usable_id) {
         // Ring 满，等待或覆盖
     }
     ```

  2️⃣ 确定槽位 ID
     位置：stitch_ipc_producer.cpp, 行 ~312
     关键代码：
     ```cpp
     uint32_t slot_id = get_next_slot_id(frame_id);  // 轮转
     SlotMetadata* slot = &shm_ctrl->slots[slot_id];  // ← SHM 中的槽
     ```

  3️⃣ GPU → GPU 拷贝数据（高速）
     位置：stitch_ipc_producer.cpp, 行 ~318-340
     关键代码：
     ```cpp
     err = cudaMemcpy2DAsync(
         gpu_ring_y[slot_id],     // 目标（GPU 显存）
         stride_y,
         gpu_frame_y,             // 源（输入 GPU 显存）
         stride_y,
         frame_width_, frame_height_,
         cudaMemcpyDeviceToDevice,  // ← GPU 内部直传
         gpu_stream);
     
     err = cudaEventRecord(gpu_events[slot_id], gpu_stream);  // ← 同步
     err = cudaStreamSynchronize(gpu_stream);  // ← 等待完成
     ```

  4️⃣ 更新 SHM 元数据（控制信息）
     位置：stitch_ipc_producer.cpp, 行 ~365-390
     关键代码：
     ```cpp
     // 更新元数据
     slot->frame_id = frame_id;
     slot->pts = pts;
     slot->stride_y = stride_y;
     slot->stride_uv = stride_uv;
     slot->timestamp_ns = get_timestamp_ns();
     
     // 原子递增发布序列
     uint64_t new_seq = __sync_add_and_fetch(
         &shm_ctrl->latest_publish_seq, 1);
     slot->publish_seq = new_seq;
     
     // 内存屏障确保写顺序
     __sync_synchronize();
     
     // 最后设置"就绪"标志
     slot->ready_flag = 1;  // ← Volatile 写，消费者轮询检查
     
     // 更新心跳
     shm_ctrl->header.producer_heartbeat_ns = get_timestamp_ns();
     ```

  5️⃣ 定期管理消费者（每 100 帧）
     位置：stitch_ipc_producer.cpp, 行 ~290-295
     关键代码：
     ```cpp
     if ((frame_id % 100) == 0) {
         update_min_consumer_seq();   // ← 扫描消费者，计算最小进度
         cleanup_dead_consumers();    // ← 清理心跳超时的消费者
     }
     ```

💾 SHM 被修改的部分：
   ├─ shm_ctrl->latest_publish_seq++ (原子)
   ├─ shm_ctrl->latest_slot_id
   ├─ shm_ctrl->slots[slot_id].frame_id/pts/...
   ├─ shm_ctrl->slots[slot_id].ready_flag
   └─ shm_ctrl->header.producer_heartbeat_ns
```

### 👀 场景 2: 消费者如何获取帧

```
入口点：
  Consumer::fetch_latest_frame()
    └─ StitchIPCConsumer::fetch_latest_frame()

代码流：
  1️⃣ 从 SHM 读取最新槽位信息
     位置：stitch_ipc_consumer.cpp, 行 ~260-280
     关键代码：
     ```cpp
     uint32_t slot_id = shm_ctrl->latest_slot_id;  // ← 从 SHM 读
     SlotMetadata* slot = &shm_ctrl->slots[slot_id];
     ```

  2️⃣ 获取 GPU 数据
     位置：stitch_ipc_consumer.cpp, 行 ~280-310
     关键代码：
     ```cpp
     // 导入 GPU 事件句柄（从 SHM 中读取）
     cudaIpcEventHandle_t event_handle = slot->gpu_event_handle;
     cudaEvent_t event;
     cudaIpcOpenEventHandle(&event, event_handle);
     
     // 等待 GPU 完成数据传输
     cudaEventSynchronize(event);  // ← 等待前面的 GPU 操作
     
     // 获取 GPU 显存指针（已在 connect() 时导入）
     uint8_t* gpu_y_ptr = imported_gpu_ptrs_y[slot_id];
     uint8_t* gpu_uv_ptr = imported_gpu_ptrs_uv[slot_id];
     // ← 这些是零拷贝的 GPU 显存指针！
     ```

  3️⃣ 向 SHM 报告自己的进度（多消费者关键！）
     位置：stitch_ipc_consumer.cpp, 行 ~295-310
     关键代码：
     ```cpp
     // 原子地更新自己的消费进度
     ConsumerState& my_state = shm_ctrl->consumers[consumer_id_];
     my_state.consumer_seq = frame_id;      // ← SHM 中的我的 seq
     my_state.last_heartbeat_ns = get_timestamp_ns();  // ← 心跳
     my_state.frames_consumed++;
     
     // 生产者会读这些字段来计算 min_consumer_seq
     ```

💾 消费者修改的 SHM 部分：
   ├─ shm_ctrl->consumers[my_id].consumer_seq
   ├─ shm_ctrl->consumers[my_id].last_heartbeat_ns
   └─ shm_ctrl->consumers[my_id].frames_consumed
```

### 🔄 场景 3: 生产者如何管理多消费者

```
代码位置：stitch_ipc_producer.cpp, 行 ~418-495

进程：
  1️⃣ 每 100 帧自动触发
     ```cpp
     if ((frame_id % 100) == 0) {
         update_min_consumer_seq();
     }
     ```

  2️⃣ 扫描所有消费者分两步
     
     第一步：检测死消费者
     ```cpp
     void StitchIPCProducer::update_min_consumer_seq() {
         uint64_t now_ns = get_timestamp_ns();
         const uint32_t HEARTBEAT_TIMEOUT_NS = 5000000000ULL;  // 5s
         
         for (uint32_t i = 0; i < MAX_CONSUMERS; i++) {
             ConsumerState& cons = shm_ctrl->consumers[i];
             
             if (!cons.valid_flag) continue;  // 已死或空闲
             
             // 检查心跳年龄
             uint64_t age = now_ns - cons.last_heartbeat_ns;
             if (age > HEARTBEAT_TIMEOUT_NS) {
                 // 超过 5 秒无响应，标记为死亡
                 cons.valid_flag = 0;  // ← 自动清理！
                 LOG_WARN("Consumer %u dead", i);
                 continue;
             }
             
             // 计算最小值
             if (cons.consumer_seq < min_seq) {
                 min_seq = cons.consumer_seq;
             }
         }
     }
     ```
     
     第二步：计算新的 Ring Buffer 保护范围
     ```cpp
     // 如果没有活跃消费者，使用生产者的发布进度
     if (min_seq == UINT64_MAX) {
         min_seq = shm_ctrl->latest_publish_seq;
     }
     
     // 原子更新全局最小序列号
     __sync_lock_test_and_set(&shm_ctrl->min_consumer_seq, min_seq);
     //                                                    ↑
     //  这个值决定了 Ring Buffer 的保护范围：
     //  [min_consumer_seq, min_consumer_seq + ring_size)
     ```

  3️⃣ 效果：最慢消费者的数据永不被覆盖
     ```
     如果消费者进度：
       - 消费者 0: seq = 100
       - 消费者 1: seq = 50   ← 最慢
       - 消费者 2: seq = 80
       - 消费者 3: 已死
     
     那么：
       - min_consumer_seq = 50
       - 受保护范围 = [50, 50+8) = [50, 58)
       - 生产者可安全发布 50-57
       - 帧 42-49 可被覆盖
     ```
```

---

## 🎓 关键 API 参考

### GPU CUDA IPC 的关键 API

```cpp
// 1. 分配 GPU 显存
cudaMallocPitch(&ptr, &pitch, width, height)
  // 分配行对齐的 GPU 显存（性能最优）

// 2. GPU → GPU 拷贝
cudaMemcpy2DAsync(dst, dst_pitch, src, src_pitch, 
                  width, height, cudaMemcpyDeviceToDevice, stream)
  // 异步 GPU 内存拷贝（不阻塞 CPU）
  // cudaMemcpyDeviceToDevice: GPU 内部直传（无 CPU 中介）

// 3. GPU 事件记录
cudaEventRecord(event, stream)
  // 在 stream 上记录执行点（用于同步）

// 4. 等待 GPU 完成
cudaStreamSynchronize(stream)
cudaEventSynchronize(event)
  // CPU 等待 GPU 完成（从 CPU 到 GPU 的同步）

// 5. 导出 IPC 句柄
cudaIpcGetMemHandle(&handle, gpu_ptr)      // 生产者
cudaIpcOpenMemHandle(&ptr, handle)         // 消费者

cudaIpcGetEventHandle(&handle, event)      // 生产者
cudaIpcOpenEventHandle(&event, handle)     // 消费者
  // 跨进程 GPU 资源共享
```

### CPU POSIX SHM 的关键 API

```cpp
// 1. 创建/打开 SHM
int fd = shm_open("/shm_name", O_CREAT | O_RDWR, 0666)
  // 创建 POSIX SHM 对象（在 /dev/shm 中）

// 2. 设置 SHM 大小
ftruncate(fd, size)
  // 设置 SHM 对象的大小

// 3. 映射到内存
void* addr = mmap(nullptr, size, PROT_READ | PROT_WRITE,
                  MAP_SHARED, fd, 0)
  // 映射到进程虚拟地址（多进程可见）

// 4. 原子操作
__sync_add_and_fetch(&var, 1)      // 原子递增
__sync_lock_test_and_set(&var, val) // 原子赋值
__sync_bool_compare_and_swap(&var, old, new)  // CAS
  // Lock-free 同步原语

// 5. 内存屏障
__sync_synchronize()
  // 确保所有内存操作都已完成（防止编译器乱序）
```

---

## 🔍 方便快速跳转的代码片段

### ✅ 最重要的三个地方

**1️⃣ GPU 数据传输（高速）**
```
文件：stitch_ipc_producer.cpp, 行 318-340
查找：cudaMemcpy2DAsync
内容：GPU → GPU 高速拷贝
```

**2️⃣ SHM 控制信息（低速但关键）**
```
文件：stitch_ipc_producer.cpp, 行 365-390
查找：slot->ready_flag = 1
内容：发布元数据并信号消费者
```

**3️⃣ 多消费者管理（协调中枢）**
```
文件：stitch_ipc_producer.cpp, 行 418-460
查找：update_min_consumer_seq()
内容：扫描消费者进度，更新 Ring Buffer 保护
```

---

## 📊 三个平面的大小

```
GPU 显存中：
  ├─ gpu_ring_y[8]  : 8  × (1920×1080×1)     = 16.6 MB
  ├─ gpu_ring_uv[8] : 8  × (1920×1080×0.5)   = 8.3 MB
  └─ Total GPU      : ~25 MB per consumer × 4 = 100+ MB 总

POSIX SHM 中：
  ├─ 配置       : 64 B
  ├─ 状态       : 16 B
  ├─ 消费者管理 : 192 B
  ├─ 元数据槽位 : 2048 B
  └─ Total SHM  : 1.7 KB (所有消费者共享)

GPU 事件：
  └─ gpu_events[8] : 小（内核对象）
```

---

**小贴士**：当你看到 `shm_ctrl->` 开头的变量，就知道它是在 POSIX SHM 中。当你看到 `gpu_ring_*` 或 `cudaMemcpy` 就知道它是在 GPU 显存中！
