# 快速集成指南

## 文件结构

```
components/shm/
├── CMakeLists.txt                    # 构建配置
├── INTEGRATION_GUIDE.md              # 详细设计文档
├── include/
│   ├── stitch_ipc_common.h           # 数据结构定义
│   ├── stitch_ipc_producer.h         # 生产者接口
│   └── stitch_ipc_consumer.h         # 消费者接口
├── src/
│   ├── stitch_ipc_producer.cpp       # 生产者实现
│   └── stitch_ipc_consumer.cpp       # 消费者实现
└── example/
    ├── producer_example.cpp          # 生产者集成示例
    └── consumer_example.cpp          # 消费者独立进程示例
```

## 快速开始（5 分钟）

### 1. 编译 IPC 库

```bash
cd /home/ling/stitch
mkdir -p build
cd build

# 确保主 CMakeLists.txt 包含 shm 模块
# 添加到 components/CMakeLists.txt：
# add_subdirectory(shm)

cmake ..
make -j$(nproc)
```

### 2. 集成到拼接进程

**文件**：`camera_manager/src/Pipeline.cpp`

在第 227 行 `StitchConsumer* stitch = getStitchConsumer(...)` 之后添加：

```cpp
// 添加 IPC 导出（让 AI 进程可访问）
#include "stitch_ipc_producer.h"

// 在 Pipeline::Pipeline() 构造函数中
if (p.enable_ai_ipc) {  // 从配置读取
    LOG_INFO("Enabling IPC export for AI process");
    
    // 初始化生产者
    StitchIPCProducer* ipc_prod = new StitchIPCProducer();
    if (ipc_prod->init(p.pipeline_id, 0,  // GPU 0
                       stitch->output_width, p.default_height,
                       PixelFormat::YUV420, 4) < 0) {
        LOG_ERROR("Failed to init IPC producer");
        delete ipc_prod;
    } else {
        // 创建 AIConsumer 包装（消费拼接结果并导出）
        // 这需要一个新的 Consumer 类，详见下方
    }
}
```

### 3. 创建 AIConsumer（拼接进程侧）

**文件**：新建 `camera_manager/include/AIConsumer.h`

```cpp
#ifndef AI_CONSUMER_H
#define AI_CONSUMER_H

#include "Consumer.h"
#include "stitch_ipc_producer.h"

class AIConsumer : public Consumer {
public:
    AIConsumer(uint32_t pipeline_id, uint32_t gpu_id)
        : pipeline_id_(pipeline_id), gpu_id_(gpu_id), ipc_prod(nullptr) {}
    
    ~AIConsumer() {
        if (ipc_prod) {
            ipc_prod->cleanup();
            delete ipc_prod;
        }
    }
    
    int init(uint32_t width, uint32_t height) {
        ipc_prod = new StitchIPCProducer();
        return ipc_prod->init(pipeline_id_, gpu_id_, width, height,
                             PixelFormat::YUV420, 4);  // ring_size=4
    }
    
    void run() override {
        Frame frame;
        uint64_t frame_id = 0;
        
        while (running) {
            if (!m_channel->recv(frame)) break;
            
            if (ipc_prod && frame.m_data) {
                // 发布到 AI 进程
                uint8_t* gpu_y = frame.m_data->data[0];
                uint8_t* gpu_uv = frame.m_data->data[1];
                uint32_t stride_y = frame.m_data->linesize[0];
                uint32_t stride_uv = frame.m_data->linesize[1];
                
                ipc_prod->publish_frame(gpu_y, gpu_uv, stride_y, stride_uv,
                                       frame_id ++, frame.m_timestamp);
                
                m_status.frame_cnt++;
            }
            
            av_frame_free(&frame.m_data);
        }
    }
    
    FrameChannel* getChannel2Subscribe() {
        return nullptr;  // 不向后传递
    }

private:
    uint32_t pipeline_id_;
    uint32_t gpu_id_;
    StitchIPCProducer* ipc_prod;
};

#endif
```

**文件**：`camera_manager/src/AIConsumer.cpp`

```cpp
#include "AIConsumer.h"
#include "log.hpp"

// 空实现（大部分工作在头文件中的 run()）
```

### 4. 在 Pipeline 中添加 AIConsumer

**文件**：`camera_manager/src/Pipeline.cpp`

```cpp
// 在 Pipeline 构造函数中，拼接消费者后面添加：

if (p.enable_ipc_export) {
    LOG_INFO("Creating AIConsumer for IPC export (pipeline_id=%u)", p.pipeline_id);
    
    AIConsumer* ai_consumer = new AIConsumer(p.pipeline_id, 0);  // GPU 0
    if (ai_consumer->init(stitch->output_width, p.default_height) < 0) {
        LOG_ERROR("Failed to init AIConsumer");
        delete ai_consumer;
    } else {
        ai_consumer->setChannel(stitch->getChannel2Show());
        m_consumerTask.push_back(ai_consumer);
    }
}
```

### 5. 更新配置文件格式

**文件**：`resource/cam10.json`

```json
{
    "global": {
        "loglevel": "debug",
        "type": "mp4",
        "format": "YUV420",
        "record_duration": 240,
        "record_path": "/home/ling/mp4/",
        "decoder": "h264_cuvid",
        "encoder": "h264_nvenc"
    },
    "pipeline": [
        {
            "name": "group0",
            "pipeline_id": 0,
            "enable": true,
            "use_sub_input": false,
            "main_stream": "resource/cam10/group0_mainstream.json",
            "sub_stream": "resource/cam10/group0_substream.json",
            "stitch": {
                "stitch_mode": "mapping_table"
            },
            "openTimingWatcher": true,
            "enable_ipc_export": true          // ← 新增：启用 IPC 导出
        },
        {
            "name": "group1",
            "pipeline_id": 1,
            "enable": true,
            "use_sub_input": true,
            "main_stream": "resource/cam10/group1_mainstream.json",
            "sub_stream": "resource/cam10/group1_substream.json",
            "stitch": {
                "stitch_mode": "mapping_table"
            },
            "openTimingWatcher": true,
            "enable_ipc_export": false         // ← 新增：group1 不导出（可选）
        }
    ]
}
```

### 6. 创建 AI 进程可执行文件

**文件**：`components/ai_app/CMakeLists.txt`

```cmake
add_executable(ai_process
    src/main.cpp
    src/detector.cpp
)

target_link_libraries(ai_process
    stitch_ipc
    CUDA::cudart
    # + TensorRT / ONNX Runtime 链接
)
```

**文件**：`components/ai_app/src/main.cpp`

```cpp
#include "stitch_ipc_consumer.h"
#include <stdio.h>
#include <signal.h>

static volatile bool g_running = true;

void signal_handler(int sig) {
    printf("Caught signal %d, exiting...\n", sig);
    g_running = false;
}

int main(int argc, char** argv) {
    signal(SIGINT, signal_handler);
    signal(SIGTERM, signal_handler);
    
    uint32_t pipeline_id = 0;
    if (argc > 2 && strcmp(argv[1], "--pipeline") == 0) {
        pipeline_id = atoi(argv[2]);
    }
    
    printf("AI Process starting: pipeline_id=%u\n", pipeline_id);
    
    // 连接到拼接进程
    StitchIPCConsumer consumer;
    if (consumer.connect(pipeline_id, 5000) < 0) {
        fprintf(stderr, "Failed to connect\n");
        return 1;
    }
    
    // 获取配置
    uint32_t width, height;
    PixelFormat fmt;
    consumer.get_config(width, height, fmt);
    printf("Connected: %ux%u\n", width, height);
    
    // 主循环
    FrameMetadata meta;
    uint32_t frame_cnt = 0;
    
    while (g_running) {
        int ret = consumer.fetch_latest_frame(meta, 100);
        if (ret == 1) continue;  // timeout
        if (ret < 0) break;       // error
        
        printf("Frame %u: id=%llu, GPU_ptr=%p\n",
               frame_cnt++, meta.frame_id, meta.gpu_ptr);
        
        // 在这里加入实际的检测/跟踪代码
        // inference(meta.gpu_ptr, ...);
        
        if (!consumer.is_producer_alive(2000)) {
            printf("Producer died\n");
            break;
        }
    }
    
    consumer.disconnect();
    return 0;
}
```

### 7. 编译和运行

```bash
# 编译
cd /home/ling/stitch/build
cmake ..
make -j$(nproc) ai_process

# 清理之前的 shm（重启时）
rm -f /dev/shm/stitch_ipc_*

# 启动拼接进程
./main --config resource/cam10.json &
STITCH_PID=$!

# 等待拼接启动
sleep 2

# 启动 AI 进程（分别）
./components/ai_app/ai_process --pipeline 0 &
AI_PID=$!

# 等待观察输出
sleep 5

# 清理
kill $STITCH_PID $AI_PID
```

## 检查和排障

### 查看 IPC 信息

```bash
# 列出 shm
ls -la /dev/shm/stitch_ipc_*

# 查看大小（应该是 sizeof(SharedMemControlBlock) ≈ 4 KB）
stat /dev/shm/stitch_ipc_ctrl_0

# 读取生产者状态（使用 gdb 或自定义工具）
cat /proc/$(pidof main)/maps | grep stitch_ipc
```

### 日志级别

在 AI 进程中增加调试打印：

```cpp
// 在 stitch_ipc_consumer.cpp 中改
#define LOG_DEBUG(fmt, ...) fprintf(stderr, "[DEBUG] " fmt "\n", ##__VA_ARGS__)

// 在连接时
int ret = consumer.connect(pipeline_id, 5000);
printf("Connect result: %d\n", ret);
```

## 性能指标

期望数值：

| 指标 | 预期值 |
|-----|--------|
| 端到端延迟（E2E） | < 50 ms |
| 丢帧率（健康状态） | 0% |
| GPU 显存占用（4-slot ring） | ~270 MB (group0) |
| CPU 显存占用 | < 10 MB（shm 本身） |
| 单帧发布时间 | < 1 ms |

## 已知限制

1. **单消费者**：当前只支持一个 AI 进程；多消费者需要扩展 consumer state 数组
2. **同 GPU**：生产者和消费者必须能访问同一块 GPU（不支持跨机器）
3. **Y/UV 分离**：目前 IPC 句柄仅映射 Y 平面；实际使用时需要额外处理 UV

## 下一步

1. 实现完整的 `AIConsumer` 类和 config 字段
2. 添加多消费者支持（如果需要）
3. 集成实际的 YOLO/mmdet 推理引擎
4. 添加完整的错误恢复和健康检查

---

**质量检查清单**：
- [ ] 编译无错误和警告
- [ ] 拼接进程启动时 shm 被创建
- [ ] AI 进程能连接并接收帧
- [ ] GPU 数据无损（可通过 memcmp 验证）
- [ ] 端到端延迟在预期范围
- [ ] 正常退出无内存泄漏
