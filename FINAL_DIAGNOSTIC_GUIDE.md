# GPU IPC 系统诊断 - 最终修复方案

## 🔴 当前问题状态

### 问题症状
```
❌ [ERROR] Failed to copy UV plane: invalid argument
❌ [WARN] Ring buffer full (frame_id=29, ...)
❌ [AI] 消费者无法接收帧（等待超时）
```

### 已应用的修复（已完成）
✅ 添加 nullptr 检查 - stitch_ipc_producer.cpp  
✅ 修复所有格式化字符串 - AIConsumer.cpp  
✅ spdlog v12 指针转换 - (void*) 转换  
✅ 增强诊断日志 - 前 10 帧详细输出

---

## 🧪 下一步诊断

### 方案 1: 快速诊断（推荐）

```bash
cd /home/ling/stitch
bash run_diagnostic.sh
```

这会：
1. 编译最新代码  
2. 运行 20 秒的诊断
3. 输出关键的诊断信息
4. 保存详细日志到 /tmp/

### 方案 2: 手动运行

**终端 1 - 启动相机：**
```bash
cd /home/ling/stitch
bash start_camera.sh -c cam10 2>&1 | grep -E "AIConsumer|Frame|publish|Failed|Ring"
```

**终端 2 - 启动 AI 消费者：**
```bash
./build/ai_demo 0 2>&1 | head -50
```

---

## 📊 期望看到的诊断输出

### 如果一切正常 ✅
```
[INFO] AIConsumer: Frame 0 - Resolution: 30720x2160 | Y_ptr=0x123456, UV_ptr=0x789abc | stride_y=30720, stride_uv=30720
[INFO] AIConsumer: Frame 1 - Resolution: 30720x2160 | Y_ptr=0x234567, UV_ptr=0x89abcd | ...
[INFO] publish_frame diagnostic: id=0 | Y:(ptr=0x123456, size=... bytes, stride=30720) | UV:(ptr=0x789abc, size=..., stride=30720)
[AI] 已接收帧 0
[AI] 已接收帧 1
总帧数: 50+
```

### 如果 UV 为 nullptr ❌
```
[INFO] AIConsumer: Frame 0 - Resolution: 30720x2160 | Y_ptr=0x123456, UV_ptr=0x0 | ...
         ↑ UV 指针为 0，这是问题！
[ERROR] Invalid frame pointers (frame_id=0): gpu_frame_y=0x123456, gpu_frame_uv=0x0
```

### 如果结构未初始化 ❌
```
[ERROR] Invalid frame sizes (frame_id=0): Y=0 bytes, UV=0 bytes
```

---

## 🔍 诊断数据解读

| 诊断输出 | 含义 | 解决方法 |
|---------|------|--------|
| `UV_ptr=0x0` | UV 平面为 nullptr | 检查 Stitch 框架生成的帧 |
| `UV_ptr=0x123...` (有效值) | UV 指针正常 | 问题可能在 stride 或大小 |
| `Failed to copy UV plane` | CUDA 操作失败 | 可能内存不足或 stride 错误 |
| `Ring buffer full` | 消费者跟不上 | Ring buffer 太小或消费者太慢 |
| `等待新帧` (持续) | 消费者无数据 | 生产者可能没有成功发布帧 |

---

## 🛠️ 根据诊断结果的修复

### 如果是 UV 指针为 nullptr（最可能）

**原因**: Stitch 框架生成的帧不包含 UV 平面  
**位置**: camera_manager/src/AIConsumer.cpp 第 95-98 行（现有检查）

**解决方案**:
```cpp
// 现有代码应该跳过这个帧
if (!frame.m_data->data[1]) {
    LOG_WARN("Frame has no UV data");
    return;  // 跳过此帧
}
```

分析：这说明拼接框架生成的 AVFrame 不完整。

### 如果是"Failed to copy UV plane"但指针有效

**可能原因**:
1. GPU 内存不足（30720×2160 很大）
2. Stride 处理不当
3. 指针指向无效的 GPU 内存

**修复**:
```cpp
// 在 publish_frame() 中改为 2D 拷贝，处理 stride
err = cudaMemcpy2DAsync(
    gpu_ring_uv[slot_id],
    uv_width,         // 目标行距
    gpu_frame_uv,
    stride_uv,        // 源行距（可能有填充）
    uv_width,         // 每行字节数
    uv_height,        // 行数
    cudaMemcpyDeviceToDevice,
    gpu_stream);
```

---

## 📝 关键文件修改清单

| 文件 | 修改 | 状态 |
|------|------|------|
| stitch_ipc_producer.cpp | nullptr 检查 + 诊断日志 | ✅ 完成 |
| AIConsumer.cpp | 格式化字符串修复 + 诊断日志 | ✅ 完成 |
| AIConsumer.cpp | 前 10 帧详细输出 | ✅ 完成 |

---

## 🚀 立即行动

1. **编译最新代码**:
   ```bash
   cd /home/ling/stitch/build
   cmake ..
   make -j4
   ```

2. **运行诊断**:
   ```bash
   bash /home/ling/stitch/run_diagnostic.sh
   ```

3. **分析输出**:
   - 查看 AIConsumer 输出的 Frame 诊断
   - 检查是否出现 `UV_ptr=0x0` 或其他错误
   - 记录第一个失败的帧 ID 和错误信息

4. **反馈诊断结果**:
   - 分享 `/tmp/ai_pipeline.log` 的前 30 行
   - 分享 `/tmp/ai_consumer.log` 的前 30 行

---

## 💡 快速判断

看到的输出 → 问题所在：

| 输出 | 问题 |
|------|------|
| `UV_ptr=0x0` | **Stitch 生成的帧不完整** |
| `invalid argument` + `UV_ptr=0x...` | **GPU 内存问题或 Stride 问题** |  
| `Ring buffer full` + 消费者等待 | **消费者无法读取帧** |
| 无诊断日志输出 | **代码未更新或编译缓存** |

---

## 📞 高级调试（如果诊断仍无解）

1. **检查 GPU 内存**:
   ```bash
   nvidia-smi -q -d MEMORY
   # 应该有 > 1GB 可用内存
   ```

2. **检查 CUDA 运行时**:
   ```bash
   cuda-memcheck ./build/stitch_app
   ```

3. **使用 CUDA 调试器**:
   ```bash
   cuda-gdb --args ./build/stitch_app -p config.json
   ```

---

**下一步**: 运行 `bash run_diagnostic.sh` 并分享诊断输出
