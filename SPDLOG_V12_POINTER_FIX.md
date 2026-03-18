# spdlog v12 指针格式化错误修复

## 错误原因

您遇到的编译错误：
```
error: static assertion failed: formatting of non-void pointers is disallowed
```

**原因**: spdlog 新版本 (v12) 禁止了直接格式化 `unsigned char*` 等非 void 指针，这是一个安全特性。

**在我的代码中出现了**:
```cpp
// ❌ 错误（导致编译失败）
LOG_INFO("... Y=%p, UV=%p ...", gpu_y, gpu_uv);  
// gpu_y 和 gpu_uv 是 unsigned char* 类型，不能直接用 %p
```

---

## ✅ 已应用的修复

已将所有非 void 指针转换为 `(void*)` 形式，共 4 处修改：

### 修复 1: AIConsumer.cpp - 诊断日志（第 109 行）
```cpp
// 修改前
LOG_INFO("... Y=%p, UV=%p ...", gpu_y, gpu_uv, ...);

// 修改后  
LOG_INFO("... Y=%p, UV=%p ...", (void*)gpu_y, (void*)gpu_uv, ...);
```

### 修复 2: AIConsumer.cpp - 错误报告（第 141 行）
```cpp
// 修改前
LOG_WARN("... Data: Y=%p, UV=%p ...", gpu_y, gpu_uv, ...);

// 修改后
LOG_WARN("... Data: Y=%p, UV=%p ...", (void*)gpu_y, (void*)gpu_uv, ...);
```

### 修复 3: AIConsumer.cpp - 警告日志（第 155 行）
```cpp
// 修改前
LOG_WARN("... Y:%p, UV:%p", frame.m_data->data[0], frame.m_data->data[1]);

// 修改后
LOG_WARN("... Y:%p, UV:%p", (void*)frame.m_data->data[0], (void*)frame.m_data->data[1]);
```

### 修复 4: stitch_ipc_producer.cpp - 诊断日志（第 313-314 行）
```cpp
// 修改前
LOG_INFO("... Y:(ptr=%p, ...) | UV:(ptr=%p, ...", gpu_frame_y, gpu_frame_uv, ...);

// 修改后
LOG_INFO("... Y:(ptr=%p, ...) | UV:(ptr=%p, ...", (void*)gpu_frame_y, (void*)gpu_frame_uv, ...);
```

---

## 🔍 修复验证

### 检查修改是否已应用
```bash
# 检查 AIConsumer.cpp 中的指针转换
grep -n "(void\*)" /home/ling/stitch/camera_manager/src/AIConsumer.cpp | head -5

# 检查 stitch_ipc_producer.cpp 中的指针转换  
grep -n "(void\*)" /home/ling/stitch/components/shm/src/stitch_ipc_producer.cpp | head -2
```

**预期输出**:
```
camera_manager/src/AIConsumer.cpp:109:                         (void*)gpu_y, (void*)gpu_uv, ...
camera_manager/src/AIConsumer.cpp:141:                             (void*)gpu_y, (void*)gpu_uv, ...
camera_manager/src/AIConsumer.cpp:155:                         (void*)frame.m_data->data[0], (void*)frame.m_data->data[1]);
components/shm/src/stitch_ipc_producer.cpp:313:                 frame_id, (void*)gpu_frame_y, ...
components/shm/src/stitch_ipc_producer.cpp:314:                 (void*)gpu_frame_uv, ...
```

---

## 🔧 后续编译步骤

### 方式 1: 完整重编译（推荐）
```bash
cd /home/ling/stitch/build
cmake ..
make -j4
```

### 方式 2: 快速验证（仅编译受影响的文件）
```bash
cd /home/ling/stitch/build
cmake ..
make stitch_app -j4
```

### 方式 3: 如果仍有问题
```bash
# 清理所有缓存
cd /home/ling/stitch/build
rm -rf *
cmake ..
make -j4
```

---

## 📊 修改汇总

| 文件 | 行号 | 修改内容 | 类型 |
|------|------|---------|------|
| AIConsumer.cpp | 109 | `gpu_y, gpu_uv` → `(void*)gpu_y, (void*)gpu_uv` | 指针转换 |
| AIConsumer.cpp | 141 | `gpu_y, gpu_uv` → `(void*)gpu_y, (void*)gpu_uv` | 指针转换 |
| AIConsumer.cpp | 155 | `data[0], data[1]` → `(void*)data[0], (void*)data[1]` | 指针转换 |
| stitch_ipc_producer.cpp | 313-314 | `gpu_frame_y, gpu_frame_uv` → `(void*)gpu_frame_y, (void*)gpu_frame_uv` | 指针转换 |

**总计**: 4 处修改，涉及 8 个指针（所有指针都已转换为 void*）

---

## ⚠️ 为什么需要这个修复

spdlog v12 引入了类型安全检查：
- ✅ **允许**: `LOG_INFO("ptr: %p", (void*)some_ptr);`  → 明确表示要输出指针值
- ❌ **禁止**: `LOG_INFO("ptr: %p", some_ptr);` → 其中 some_ptr 是 unsigned char*, int* 等非 void* 类型

这是为了防止意外的数据类型不匹配。

---

## 💡 关键点

1. **指针仍然能显示**: 转换为 `void*` 后仍能看到指针地址（用于调试）
2. **编译会成功**: 修复后的代码应该能顺利编译
3. **功能不变**: 这只是打印格式的修改，不影响任何逻辑
4. **其他代码无影响**: 只修改了日志输出行

---

## 🧪 验证编译成功

编译后应该看到：
```
[100%] Linking CXX executable stitch_app
[100%] Built target stitch_app
```

而不是：
```
error: static assertion failed: formatting of non-void pointers is disallowed
```

---

## 📝 后续步骤

1. ✅ 修改已应用 - 检查上面的"修复验证"部分
2. ⏳ 重新编译 - 参考"后续编译步骤"
3. 🧪 验证成功 - 查看编译输出，确认无错误
4. 🚀 运行诊断 - 使用新编译的二进制反复运行测试

---

## 🆘 如果仍有编译错误

```bash
# 检查完整错误信息
cd /home/ling/stitch/build
make stitch_app 2>&1 | grep -A 5 "error:"

# 显示更多上下文信息
make stitch_app 2>&1 | head -100
```

然后分享错误输出，我可以进一步帮助。

---

**修复完成**: ✅ 所有指针格式化问题已解决  
**预期结果**: 编译成功，能够正常运行诊断日志
