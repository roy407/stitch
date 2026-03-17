/**
 * 示例 1：生产者端（拼接进程）如何使用 StitchIPCProducer
 * 
 * 这个示例展示如何在 StitchConsumer 之后挂一个 AIConsumer，
 * 将拼接结果通过 GPU IPC 导出给目标检测进程。
 */

#include "stitch_ipc_producer.h"
#include <stdio.h>
#include <unistd.h>
#include <cuda_runtime.h>

// 伪代码：在你的 StitchConsumer 后面添加 AIConsumer
class AIConsumer {
public:
    AIConsumer() : ipc_producer(nullptr), initialized(false) {}

    /**
     * 初始化 AIConsumer
     * 这个函数在 Pipeline 构造时调用
     */
    int init(uint32_t pipeline_id, uint32_t gpu_id,
             uint32_t width, uint32_t height, uint32_t ring_size = 4) {
        ipc_producer = new StitchIPCProducer();
        
        // 初始化 IPC 通道
        if (ipc_producer->init(pipeline_id, gpu_id, width, height,
                               PixelFormat::YUV420, ring_size) < 0) {
            fprintf(stderr, "Failed to init IPC producer\n");
            delete ipc_producer;
            ipc_producer = nullptr;
            return -1;
        }

        initialized = true;
        fprintf(stdout, "AIConsumer initialized for pipeline %u\n", pipeline_id);
        return 0;
    }

    /**
     * 消费一帧拼接结果
     * 这个函数由消费者线程调用（类似 StitchConsumer::run()）
     */
    void run() {
        // 伪代码：从前级消费者接收帧
        Frame frame;
        
        while (running) {
            if (!m_channel->recv(frame)) break;  // 接收拼接后的帧
            
            if (frame.m_data == nullptr) continue;

            // 假设这里 frame.m_data 已经是 GPU frame（AV_PIX_FMT_CUDA）
            // 提取 Y 和 UV 平面指针
            uint8_t* gpu_y = frame.m_data->data[0];
            uint8_t* gpu_uv = frame.m_data->data[1];
            uint32_t stride_y = frame.m_data->linesize[0];
            uint32_t stride_uv = frame.m_data->linesize[1];

            // 发布这一帧给 AI 进程
            if (ipc_producer->publish_frame(gpu_y, gpu_uv, stride_y, stride_uv,
                                           frame_id, frame.m_timestamp) < 0) {
                fprintf(stderr, "Failed to publish frame %llu\n", frame_id);
            }

            frame_id++;
            av_frame_free(&frame.m_data);
        }
    }

    /**
     * 清理
     */
    ~AIConsumer() {
        if (ipc_producer) {
            ipc_producer->cleanup();
            delete ipc_producer;
            ipc_producer = nullptr;
        }
    }

private:
    StitchIPCProducer* ipc_producer;
    FrameChannel* m_channel;
    uint64_t frame_id = 0;
    bool initialized = false;
    bool running = true;
};

// ============================================================================
// 集成到你的 Pipeline 中的方式
// ============================================================================

/*
在 camera_manager/src/Pipeline.cpp 中，Pipeline 构造函数的末尾添加：

    // 在拼接消费者后面添加 AIConsumer
    AIConsumer* ai_consumer = new AIConsumer();
    if (ai_consumer->init(p.pipeline_id, 0,  // 假设用 GPU 0
                          output_width, p.default_height, 4) < 0) {
        LOG_ERROR("Failed to init AIConsumer");
        delete ai_consumer;
    } else {
        ai_consumer->setChannel(stitch->getChannel2Show());  // 连接到拼接输出
        m_consumerTask.push_back(ai_consumer);
    }
*/
