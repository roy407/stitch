/**
 * 示例 2：消费者端（目标检测/跟踪进程）如何使用 StitchIPCConsumer
 * 
 * 这是一个独立的进程，启动后会自动连接到拼接进程的 IPC 通道，
 * 然后持续拉取最新拼接帧，在 GPU 上进行检测/跟踪。
 */

#include "stitch_ipc_consumer.h"
#include <stdio.h>
#include <unistd.h>
#include <signal.h>
#include <cuda_runtime.h>

// 全局状态
static volatile bool g_running = true;

void signal_handler(int sig) {
    printf("Caught signal %d, exiting...\n", sig);
    g_running = false;
}

/**
 * 伪代码：目标检测模块（YOLO、mmdet 等）
 * 假设已集成 CUDA 推理引擎
 */
class TargetDetector {
public:
    // 初始化模型
    int init_model(const char* model_path) {
        // 加载 YOLO/mmdet 模型到 GPU...
        printf("Model initialized\n");
        return 0;
    }

    // 在 GPU 上执行推理
    // frame_data: GPU Y 平面指针
    // width, height, stride: 帧参数
    // 返回检测结果
    int infer(uint8_t* frame_data, uint32_t width, uint32_t height,
              uint32_t stride, std::vector<DetectionBox>& results) {
        // 调用 CUDA kernel + TensorRT/ONNX Runtime
        // 伪代码示例
        // cudaKernel_preprocess<<<...>>>(frame_data, ...);
        // model->infer(...);
        // cudaKernel_postprocess<<<...>>>(results_gpu, ...);
        
        printf("Inference done: %zu boxes\n", results.size());
        return 0;
    }

private:
    struct DetectionBox {
        float x, y, w, h;
        float confidence;
        int class_id;
    };
};

/**
 * 目标跟踪模块
 */
class TargetTracker {
public:
    // 更新跟踪状态
    void update(const std::vector<DetectionBox>& detections,
                uint64_t frame_id, uint64_t pts_us) {
        // 关联新检测到旧轨迹
        // 更新卡尔曼滤波器
        // 输出轨迹 ID
        printf("Tracker: %zu objects, frame_id=%llu\n",
               detections.size(), frame_id);
    }

private:
    // 卡尔曼滤波器、匹配算法等
};

/**
 * 主应用类
 */
class AIApp {
public:
    AIApp() : consumer(nullptr), detector(nullptr), tracker(nullptr) {}

    int run(uint32_t pipeline_id, const char* model_path) {
        // 1. 连接到拼接进程
        consumer = new StitchIPCConsumer();
        if (consumer->connect(pipeline_id, 5000) < 0) {
            fprintf(stderr, "Failed to connect to IPC\n");
            return -1;
        }

        // 验证配置
        uint32_t width, height;
        PixelFormat fmt;
        consumer->get_config(width, height, fmt);
        printf("Connected: %ux%u, format=%d\n", width, height, (int)fmt);

        // 2. 初始化检测器和跟踪器
        detector = new TargetDetector();
        tracker = new TargetTracker();
        
        if (detector->init_model(model_path) < 0) {
            fprintf(stderr, "Failed to init detector\n");
            return -1;
        }

        // 3. 主循环：拉取帧 -> 推理 -> 跟踪
        FrameMetadata meta;
        
        while (g_running) {
            // 等待并拉取最新帧（超时 100ms）
            int ret = consumer->fetch_latest_frame(meta, 100);
            if (ret == 1) {
                // timeout，继续等待
                continue;
            } else if (ret < 0) {
                fprintf(stderr, "Failed to fetch frame\n");
                break;
            }

            printf("Got frame: id=%llu, pts=%llu, addr=%p\n",
                   meta.frame_id, meta.pts, meta.gpu_ptr);

            // 在 GPU 上执行推理
            std::vector<DetectionBox> detections;
            if (detector->infer(meta.gpu_ptr, meta.width, meta.height,
                               meta.stride_y, detections) < 0) {
                fprintf(stderr, "Inference failed\n");
                continue;
            }

            // 更新跟踪器
            tracker->update(detections, meta.frame_id, meta.pts);

            // 检查生产者是否还活着
            if (!consumer->is_producer_alive(2000)) {
                printf("Producer died, exiting\n");
                break;
            }
        }

        return 0;
    }

    ~AIApp() {
        if (consumer) {
            consumer->disconnect();
            delete consumer;
        }
        if (detector) {
            delete detector;
        }
        if (tracker) {
            delete tracker;
        }
    }

private:
    StitchIPCConsumer* consumer;
    TargetDetector* detector;
    TargetTracker* tracker;

    struct DetectionBox {
        float x, y, w, h;
        float confidence;
        int class_id;
    };
};

/**
 * 入口点
 */
int main(int argc, char** argv) {
    signal(SIGINT, signal_handler);
    signal(SIGTERM, signal_handler);

    // 使用示例：./ai_proc --pipeline 0 --model yolo.pt
    uint32_t pipeline_id = 0;
    const char* model_path = "models/yolo.pt";

    if (argc > 2) {
        for (int i = 1; i < argc - 1; i++) {
            if (strcmp(argv[i], "--pipeline") == 0) {
                pipeline_id = atoi(argv[i + 1]);
            } else if (strcmp(argv[i], "--model") == 0) {
                model_path = argv[i + 1];
            }
        }
    }

    printf("AI App starting: pipeline=%u, model=%s\n", pipeline_id, model_path);

    AIApp app;
    int ret = app.run(pipeline_id, model_path);

    printf("AI App exiting with code %d\n", ret);
    return ret;
}
