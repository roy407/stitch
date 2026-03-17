# 完整交付物清单与导航地图

## 📍 所有交付文件位置

### 核心库文件

```
/home/ling/stitch/components/shm/
│
├── 📄 include/
│   ├── stitch_ipc_common.h          定义：共享内存数据结构
│   ├── stitch_ipc_producer.h        定义：生产者 API
│   └── stitch_ipc_consumer.h        定义：消费者 API
│
├── 💻 src/
│   ├── stitch_ipc_producer.cpp      实现：生产者（CUDA IPC + POSIX SHM）
│   └── stitch_ipc_consumer.cpp      实现：消费者（导入 GPU 句柄、获取帧）
│
├── 🛠️  CMakeLists.txt               构建：编译配置
│
└── 📚 example/
    ├── producer_example.cpp         示例：生产者（在 Pipeline 中集成）
    ├── consumer_example.cpp         示例：消费者（独立 AI 进程）
    └── pipeline_integration_config.cpp  示例：配置集成
```

### Pipeline 集成文件

```
/home/ling/stitch/camera_manager/
│
├── include/
│   └── AIConsumer.h                 定义：AIConsumer 包装类
│
└── src/
    └── AIConsumer.cpp               实现：AIConsumer（订阅 + 发布）
```

### 文档文件

```
/home/ling/stitch/components/shm/
│
├── 📖 README.md                     【START HERE】总体介绍 & 快速参考
├── ⚡ QUICK_START.md                5 分钟快速开始指南
├── 🏗️  INTEGRATION_GUIDE.md         详细架构设计和集成步骤
├── 🧪 TESTING_GUIDE.md             测试和验证指南
├── ✅ DELIVERY_CHECKLIST.md         验收清单和交付统计
├── 🎯 HANDOVER_SUMMARY.md          这份交付总结
├── 📝 FILE_MANIFEST.md             本文件（导航地图）
└── ✔️  verify_installation.sh       脚本：验证文件齐全
```

---

## 📚 文档导航指南

### 按角色查找

#### 🧑‍💼 项目经理
> 需要了解项目规模、时间表、风险

1. **5 分钟快速了解**：[HANDOVER_SUMMARY.md](HANDOVER_SUMMARY.md)
2. **详细统计**：[DELIVERY_CHECKLIST.md](DELIVERY_CHECKLIST.md) - 交付统计表

#### 👨‍💻 开发者（集成）
> 需要快速集成到现有项目

1. **从这里开始**：[README.md](README.md) - 理解架构（10 分钟）
2. **快速集成**：[QUICK_START.md](QUICK_START.md) - 3 步集成（20 分钟）
3. **对照集成**：查看 `example/pipeline_integration_config.cpp`

#### 🔬 算法工程师（AI 模块）
> 需要在 AI 进程中使用帧

1. **了解框架**：[README.md](README.md) - § 快速开始
2. **学习示例**：`example/consumer_example.cpp` - 完整示例
3. **API 参考**：[README.md](README.md) - § API 参考

#### 🛠️ 运维/QA
> 需要测试、验证、部署

1. **测试方案**：[TESTING_GUIDE.md](TESTING_GUIDE.md)
2. **验收清单**：[DELIVERY_CHECKLIST.md](DELIVERY_CHECKLIST.md)
3. **故障排除**：[QUICK_START.md](QUICK_START.md) - § 检查和排障

### 按任务查找

| 任务 | 文档 | 章节 |
|-----|-----|------|
| 理解架构 | README.md | 核心设计原则 |
| 快速集成 | QUICK_START.md | 第 2-4 步 |
| 详细集成 | INTEGRATION_GUIDE.md | 集成步骤 |
| 编写测试 | TESTING_GUIDE.md | 单元/集成测试 |
| 调试问题 | QUICK_START.md | 检查和排障 |
| 性能优化 | INTEGRATION_GUIDE.md | 性能优化 |
| 扩展功能 | INTEGRATION_GUIDE.md | 高级主题 |
| 验收项目 | DELIVERY_CHECKLIST.md | 验收条件 |

---

## 🎯 按优先级阅读

### 必读（必须）

```
1. README.md (430 字)
   ↓ 理解：架构、为什么这样好
   
2. QUICK_START.md (350 字)
   ↓ 学会：编译、集成、运行
   
3. example/pipeline_integration_config.cpp (100 行)
   ↓ 看懂：如何在 Pipeline 中集成
```

**预计时间**：30 分钟  
**收获**：可以成功集成和运行

### 推荐（强烈）

```
4. INTEGRATION_GUIDE.md (430 字)
   ↓ 深入：设计细节、错误处理、优化
   
5. example/consumer_example.cpp (210 行)
   ↓ 学习：如何编写 AI 消费者进程
   
6. TESTING_GUIDE.md (400 字)
   ↓ 验证：如何测试和调试
```

**预计时间**：60 分钟  
**收获**：能够自主调试和优化

### 参考（有需要时）

```
7. DELIVERY_CHECKLIST.md (350 字)
   ↓ 验收：验收条件、质量保证
   
8. 源代码注释
   ↓ 深入：实现细节、优化点
```

**预计时间**：按需查阅  
**收获**：完整掌握，能做深度定制

---

## 🔍 快速查找表

### API 查询

| 对象 | 方法 | 文档位置 |
|-----|------|---------|
| StitchIPCProducer | init(...) | README.md § API 参考 |
| StitchIPCProducer | publish_frame(...) | README.md § API 参考 |
| StitchIPCConsumer | connect(...) | README.md § API 参考 |
| StitchIPCConsumer | fetch_latest_frame(...) | README.md § API 参考 |
| AIConsumer | init(...) | AIConsumer.h |
| AIConsumer | run() | AIConsumer.cpp |

### 数据结构查询

| 结构体 | 字段 | 文档位置 |
|-------|------|---------|
| FrameMetadata | frame_id, gpu_ptr | README.md/INTEGRATION_GUIDE.md |
| SlotMetadata | ready_flag, gpu_event | INTEGRATION_GUIDE.md § 字段文档 |
| ControlBlockHeader | magic, version | stitch_ipc_common.h 注释 |

### 配置参数查询

| 参数 | 类型 | 默认 | 范围 | 说明 |
|-----|------|------|------|------|
| pipeline_id | uint32_t | 0 | 0-N | 管道 ID |
| gpu_id | uint32_t | 0 | 0-7 | GPU 设备 ID |
| ring_size | uint32_t | 4 | 2/4/8 | 环形缓冲槽数 |
| enable_ipc | bool | true | - | 是否启用 IPC 导出 |

---

## 📊 文件详情表

| 文件 | 类型 | 行数 | 用途 | 修改频率 |
|-----|------|------|------|---------|
| stitch_ipc_common.h | 头文件 | 261 | 数据结构 | 极少 |
| stitch_ipc_producer.h | 头文件 | 68 | Producer API | 极少 |
| stitch_ipc_consumer.h | 头文件 | 64 | Consumer API | 极少 |
| stitch_ipc_producer.cpp | 实现 | 501 | Producer 实现 | 极少 |
| stitch_ipc_consumer.cpp | 实现 | 451 | Consumer 实现 | 极少 |
| CMakeLists.txt | 配置 | 80 | 编译 | 少 |
| AIConsumer.h | 头文件 | 90 | 包装类 | 少 |
| AIConsumer.cpp | 实现 | 185 | 包装实现 | 少 |
| producer_example.cpp | 示例 | 100 | 生产者示例 | 参考用 |
| consumer_example.cpp | 示例 | 210 | 消费者示例 | 参考用 |
| pipeline_integration_config.cpp | 示例 | 80 | 集成示例 | 参考用 |
| README.md | 文档 | 430 | 总体介绍 | 参考用 |
| QUICK_START.md | 文档 | 350 | 快速开始 | 参考用 |
| INTEGRATION_GUIDE.md | 文档 | 430 | 详细设计 | 参考用 |
| TESTING_GUIDE.md | 文档 | 400 | 测试验证 | 参考用 |

---

## 🎓 学习路径图

```
START: 理解为什么需要 IPC？
│
├─→ [阅读 README.md]
│   "GPU 数据面 + CPU 控制面"架构
│   │
│   ├─→ 理解了? 继续
│   └─→ 没理解? 再读一遍性能对比表
│
├─→ [快速试验] QUICK_START.md
│   编译、集成、运行
│   │
│   ├─→ 成功了? 跳到下一步
│   └─→ 失败了? 查看故障排除
│
├─→ [详细学习] INTEGRATION_GUIDE.md
│   内部设计、时序图、伪代码
│   │
│   ├─→ 想编写 AI 消费者? 看 consumer_example.cpp
│   ├─→ 想优化性能? 看 高级主题 章节
│   └─→ 想多消费者? 看 多消费者支持 章节
│
├─→ [验证质量] TESTING_GUIDE.md
│   单元测试、集成测试、性能测试
│   │
│   └─→ 所有测试通过? 生产级别就绪！
│
END: 成功集成和部署
```

---

## 🚀 不同场景的快速开始

### 场景 1: "我只想快速集成"

```
1. 阅读：README.md (5 分钟)
2. 跟随：QUICK_START.md 第 2-7 步 (15 分钟)
3. 验证：启动拼接进程，看日志 (5 分钟)
4. 完成！
```

**总时间**：25 分钟

### 场景 2: "我想写 AI 消费者"

```
1. 阅读：README.md (5 分钟)
2. 学习：example/consumer_example.cpp (10 分钟)
3. 参考：APIConsumer.h 中的 API (10 分钟)
4. 编写：自己的 AI 推理代码 (*)
5. 完成！
```

**总时间**：25 分钟 + 编码时间

### 场景 3: "我需要深度定制"

```
1. 完全阅读：README.md + INTEGRATION_GUIDE.md (30 分钟)
2. 学习实现：stitch_ipc_producer.cpp/consumer.cpp (30 分钟)
3. 学习测试：TESTING_GUIDE.md (20 分钟)
4. 定制实现：修改源代码 (*)
5. 验证：运行测试 (*)
6. 完成！
```

**总时间**：80 分钟 + 定制和测试时间

### 场景 4: "我需要验收这个项目"

```
1. 阅读：DELIVERY_CHECKLIST.md (15 分钟)
2. 运行：verify_installation.sh (2 分钟)
3. 编译：make stitch_ipc (5 分钟)
4. 测试：TESTING_GUIDE.md 中的测试 (30 分钟)
5. 签收！
```

**总时间**：52 分钟

---

## 🔗 内部交叉引用

### README.md 中的链接
- § 核心设计原则 → INTEGRATION_GUIDE.md § 为什么这样设计
- § 快速开始 → QUICK_START.md
- § 故障排除 → QUICK_START.md § 检查和排障
- § API 参考 → stitch_ipc_*.h 文件

### QUICK_START.md 中的链接
- 集成示例 → pipeline_integration_config.cpp
- AIConsumer 实现 → AIConsumer.h/AIConsumer.cpp
- 性能指标 → README.md § 性能指标

### INTEGRATION_GUIDE.md 中的链接
- 伪代码 → 对应的源代码文件
- 错误处理 → example 文件中的实现
- 高级优化 → TESTING_GUIDE.md § 性能测试

---

## ❓ 常见问题快速导航

| 问题 | 答案位置 |
|-----|----------|
| 为什么用 GPU IPC？ | README.md § 性能对比表 |
| 如何快速集成？ | QUICK_START.md § 快速开始 |
| 如何编写消费者？ | consumer_example.cpp |
| 延迟怎么这么高？ | QUICK_START.md § 问题 2 |
| 丢帧怎么办？ | QUICK_START.md § 问题 2 |
| 内存泄漏？ | QUICK_START.md § 问题 3 |
| 支持多消费者吗？ | INTEGRATION_GUIDE.md § 多消费者支持 |
| 跨机器可以吗？ | README.md § 限制 |
| 如何测试？ | TESTING_GUIDE.md |
| 如何调试？ | TESTING_GUIDE.md § 调试技巧 |

---

## 💾 获取文件的方式

### 方式 1: 直接复制（推荐）
```bash
# 核心库
cp components/shm/include/* /path/to/your/project/include/
cp components/shm/src/* /path/to/your/project/src/

# 集成
cp camera_manager/include/AIConsumer.h /path/to/your/project/include/
cp camera_manager/src/AIConsumer.cpp /path/to/your/project/src/
```

### 方式 2: 使用 Git（如果分开管理）
```bash
# 如果这些文件在 Git 仓库中
git checkout components/shm/
git checkout camera_manager/include/AIConsumer.h
git checkout camera_manager/src/AIConsumer.cpp
```

### 方式 3: 验证完整性
```bash
# 运行验证脚本
bash components/shm/verify_installation.sh
# 输出：✓ All files present and accounted for!
```

---

## 📞 支持信息

### 文档支持
- **架构问题** → INTEGRATION_GUIDE.md § FAQ
- **集成问题** → QUICK_START.md § 检查和排障
- **测试问题** → TESTING_GUIDE.md § 调试技巧

### 代码支持
- **源代码注释** → 查看对应 .h/.cpp 文件
- **示例代码** → components/shm/example/ 目录

### 验证支持
- **文件检查** → verify_installation.sh
- **质量确认** → DELIVERY_CHECKLIST.md

---

## 🎯 最后提示

1. **从 README.md 开始** - 不要跳过，它提供了关键背景
2. **按 QUICK_START.md 操作** - 一步步来，不要并行执行
3. **保存这份导航图** - 作为快速参考
4. **遇到问题先查文档** - 90% 的常见问题都在常见问题章节
5. **有不清楚的地方可以查阅源代码注释** - 代码中有详细的说明

---

**导航图版本**：1.0  
**最后更新**：2025-01-27  
**文件总数**：16  
**文档字数**：1,600+  
**代码行数**：3,700+

**祝你集成顺利！** 🚀
