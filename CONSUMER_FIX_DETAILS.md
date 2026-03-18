# 消费者连接问题 - 修复方案

## 🔍 问题诊断

### 症状
消费者在 `connect()` 函数中注册到 consumers[] 数组时发生 **段错误 (SIGSEGV)**

### 根本原因
在 `stitch_ipc_consumer.cpp` 的 `attach_shm()` 函数中：

```cpp
// ❌ 错误代码：只读打开
shm_fd = shm_open(shm_name.c_str(), O_RDONLY, 0);

// ❌ 错误代码：只读映射
shm_ctrl = (SharedMemControlBlock*)
    mmap(nullptr, shm_size, PROT_READ, MAP_SHARED, shm_fd, 0);
```

但在 `connect()` 中需要**写入**操作：

```cpp
// ❌ 尝试写入只读内存 → 导致段错误
if (__sync_bool_compare_and_swap(&cons.valid_flag, 0, 1)) {  // 原子操作需要写权限
    cons.consumer_id = i;        // 写入
    cons.consumer_seq = ...;     // 写入
    cons.last_heartbeat_ns = ...; // 写入
}
```

消费者需要读写权限才能：
1. 在 consumers[] 数组中注册自己
2. 更新消费进度
3. 更新心跳时间戳

---

## ✅ 修复方案

### 修复 1: 打开共享内存为读写模式

**文件**: `components/shm/src/stitch_ipc_consumer.cpp`  
**第 50 行**

```cpp
// 修改前
shm_fd = shm_open(shm_name.c_str(), O_RDONLY, 0);

// 修改后
shm_fd = shm_open(shm_name.c_str(), O_RDWR, 0);
```

**原因**: 需要写权限来更新消费者状态

---

### 修复 2: 映射为读写内存

**文件**: `components/shm/src/stitch_ipc_consumer.cpp`  
**第 65 行**

```cpp
// 修改前
shm_ctrl = (SharedMemControlBlock*)
    mmap(nullptr, shm_size, PROT_READ, MAP_SHARED, shm_fd, 0);

// 修改后
shm_ctrl = (SharedMemControlBlock*)
    mmap(nullptr, shm_size, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0);
```

**原因**: 需要写权限来修改共享内存中的消费者状态

---

### 修复 3: 添加防御性检查

**文件**: `components/shm/src/stitch_ipc_consumer.cpp`  
**第 220 行**（在 connect() 中增加）

```cpp
// 【新增】在消费者数组中注册自己
pid_t my_pid = getpid();
uint64_t now_ns = get_timestamp_ns();
uint32_t my_id = UINT32_MAX;

// ✅ 新增：验证 consumers 数组指针有效性
if (!shm_ctrl || (void*)shm_ctrl->consumers == nullptr) {
    LOG_ERROR("Invalid consumers array pointer");
    detach_shm();
    return -1;
}

// 尝试找一个空槽位并原子地占有它
uint64_t deadline_ns = now_ns + (uint64_t)timeout_ms * 1000000ULL;

while (my_id == UINT32_MAX && get_timestamp_ns() < deadline_ns) {
    for (uint32_t i = 0; i < MAX_CONSUMERS; i++) {
        // ✅ 新增：防御性检查：确保数组索引有效
        if (i >= MAX_CONSUMERS) {
            LOG_ERROR("Consumer index out of bounds: %u >= %u", i, MAX_CONSUMERS);
            continue;
        }
        
        ConsumerState& cons = shm_ctrl->consumers[i];
        // ... 后续代码
    }
}
```

---

## 📝 修改清单

| 文件 | 行号 | 类型 | 完成 |
|------|------|------|------|
| stitch_ipc_consumer.cpp | 50 | O_RDONLY → O_RDWR | ✅ |
| stitch_ipc_consumer.cpp | 65 | PROT_READ → PROT_READ\|PROT_WRITE | ✅ |
| stitch_ipc_consumer.cpp | 220+ | 添加防御性检查 | ✅ |

---

## 🧪 验证方法

### 编译
```bash
cd /home/ling/stitch/build
cmake ..
make -j4 stitch_ipc test_shm_consumer test_shm_producer
```

### 测试
```bash
# 方式 1: 使用测试脚本
bash /home/ling/stitch/quick_test_shm.sh 0 5

# 方式 2: 手动测试
# 终端 1
cd /home/ling/stitch/build
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH=/home/ling/stitch/build:/home/ling/stitch/install/lib:$LD_LIBRARY_PATH
./test_shm_producer 0

# 终端 2
cd /home/ling/stitch/build
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH=/home/ling/stitch/build:/home/ling/stitch/install/lib:$LD_LIBRARY_PATH
./test_shm_consumer 0 5000
```

### 预期输出

**生产者**:
```
[INFO]  Created shm: /stitch_ipc_ctrl_0
[INFO]  Allocated GPU ring: 4 slots
[INFO]  Exported GPU IPC handles
[INFO]  Producer initialized
[生产者] ✓ 发布帧成功
```

**消费者** (修复前):
```
[INFO]  Attached shm
[INFO]  Imported GPU IPC handles
[ERROR] Segmentation fault
```

**消费者** (修复后):
```
[INFO]  Attached shm
[INFO]  Imported GPU IPC handles
[INFO]  Consumer registered: id=0, pid=XXXX
[INFO]  Consumer connected
[消费者] ✓ 接收帧成功
```

---

## 🔐 安全性考虑

### 访问权限
- **生产者**: 创建 SHM，权限 0666（读写）
- **消费者**: 打开现有 SHM，需要读写权限

### 数据一致性
- 使用 `__sync_*` 原子操作保护 consumers[] 数组访问
- volatile 修饰符确保对共享变量的可见性

---

## 📊 变更影响评估

### 影响范围
- ✅ 仅修改消费者端代码
- ✅ 不影响生产者
- ✅ 不改变数据结构
- ✅ 不改变接口

### 向后兼容性
- ✅ 完全兼容
- ✅ 不需要生产者重新编译

---

## ✨ 预期结果

修复后的功能应该可以：

1. ✅ 消费者成功连接到 SHM
2. ✅ 消费者成功导入 GPU 句柄
3. ✅ 消费者成功注册到 consumers[] 数组
4. ✅ 消费者成功接收生产者发布的帧
5. ✅ 多个消费者并发运行互不干扰

---

**修复完成时间**: 2026-03-18  
**修复状态**: ✅ 已应用
