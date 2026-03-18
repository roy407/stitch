/**
 * AI 进程示例 - 接收拼接输出并显示
 * 
 * 这是一个独立进程，演示如何：
 * 1. 连接到拼接进程的 GPU IPC 通道
 * 2. 持续接收拼接帧
 * 3. 显示帧数据和统计信息
 * 
 * 编译：
 *   g++ -std=c++17 -I/path/to/components/shm/include \
 *       -L/path/to/build/components/shm \
 *       ai_consumer_demo.cpp -o ai_demo -lstitch_ipc -lcudart
 * 
 * 运行：
 *   export LD_LIBRARY_PATH=/path/to/build/components/shm:$LD_LIBRARY_PATH
 *   ./ai_demo 0  # 连接到 pipeline 0
 */

#include "stitch_ipc_consumer.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <signal.h>
#include <chrono>
#include <vector>
#include <thread>

// 全局运行标志
static volatile bool g_running = true;

// 信号处理
void signal_handler(int sig) {
    printf("\n[AI] 捕获信号 %d，退出...\n", sig);
    g_running = false;
}

/**
 * 格式化时间戳（纳秒转可读格式）
 */
double ns_to_ms(uint64_t ns) {
    return (double)ns / 1e6;
}

/**
 * 显示帧信息
 */
void print_frame_info(const FrameMetadata& meta, uint32_t frame_count) {
    printf("[AI] 帧 #%u -- ID=%llu, 分辨率=%ux%u, stride_y=%u, stride_uv=%u, "
           "pts=%.2f ms, gpu_ptr=%p\n",
           frame_count, meta.frame_id, meta.width, meta.height,
           meta.stride_y, meta.stride_uv, ns_to_ms(meta.pts), meta.gpu_ptr);
}

/**
 * 模拟目标检测处理（仅用于演示）
 * 在实际应用中，这里会调用 YOLO/TensorRT 等推理引擎
 */
int simulate_detection(const FrameMetadata& meta) {
    // 在实际应用中：
    // 1. cudaMemcpyAsync 从 meta.gpu_ptr 读取数据到 CUDA kernel
    // 2. 在 CUDA kernel 中运行 YOLO/mmdet 等模型
    // 3. 输出检测结果（目标框、置信度等）
    
    // 这里仅做模拟：根据帧号生成伪检测结果
    int num_detections = (meta.frame_id % 5) + 1;  // 伪造 1-5 个检测
    
    printf("  └─ [检测] 检测到 %d 个目标\n", num_detections);
    
    // 模拟检测耗时 1-5ms
    int detect_time_ms = (meta.frame_id % 5) + 1;
    usleep(detect_time_ms * 1000);
    
    return num_detections;
}

/**
 * 主 AI 消费者循环
 */
int main(int argc, char* argv[]) {
    if (argc < 2) {
        fprintf(stderr, "用法: %s <pipeline_id> [timeout_ms]\n", argv[0]);
        fprintf(stderr, "示例: %s 0\n", argv[0]);
        return 1;
    }

    uint32_t pipeline_id = (uint32_t)atoi(argv[1]);
    int connect_timeout = argc > 2 ? atoi(argv[2]) : 5000;

    printf("========================================\n");
    printf("  AI 消费者演示程序\n");
    printf("  连接到 Pipeline %u\n", pipeline_id);
    printf("========================================\n\n");

    // 注册信号处理
    signal(SIGINT, signal_handler);
    signal(SIGTERM, signal_handler);

    // 创建消费者
    StitchIPCConsumer consumer;
    uint32_t consumer_id = 0;
    
    printf("[AI] 连接到拼接进程...\n");
    int ret = consumer.connect(pipeline_id, connect_timeout, &consumer_id);
    if (ret < 0) {
        fprintf(stderr, "[ERROR] 连接失败，返回码=%d\n", ret);
        fprintf(stderr, "[提示] 确保拼接进程已启动并启用了 IPC 导出\n");
        return -1;
    }

    printf("[AI] ✓ 连接成功！ 消费者 ID=%u\n\n", consumer_id);

    // 获取管道配置
    uint32_t width, height;
    PixelFormat format;
    consumer.get_config(width, height, format);
    
    printf("[AI] 管道配置：\n");
    printf("  • 分辨率: %u x %u\n", width, height);
    printf("  • 像素格式: %s\n", format == PixelFormat::YUV420 ? "YUV420" : "YUV420P");
    printf("\n");

    // 统计信息
    uint32_t frame_count = 0;
    uint32_t total_detections = 0;
    uint64_t total_process_time_us = 0;
    uint32_t frames_timeout = 0;
    auto start_time = std::chrono::high_resolution_clock::now();

    printf("[AI] 开始接收帧...\n");
    printf("========================================\n\n");

    // 主循环：接收帧并处理
    while (g_running) {
        FrameMetadata meta;
        
        // 获取最新的帧（丢弃旧帧，保持最新）
        int fetch_ret = consumer.fetch_latest_frame(meta, 100);  // 100ms 超时
        
        if (fetch_ret < 0) {
            // 错误
            fprintf(stderr, "[ERROR] 获取帧失败，返回码=%d\n", fetch_ret);
            break;
        } else if (fetch_ret == 1) {
            // 超时（无新帧）- 继续等待
            frames_timeout++;
            if ((frames_timeout % 10) == 0) {
                printf("[AI] 等待新帧... (超时计数=%u)\n", frames_timeout);
            }
            continue;
        }

        // fetch_ret == 0：成功获取帧
        frames_timeout = 0;
        frame_count++;

        // 记录处理开始时间
        auto process_start = std::chrono::high_resolution_clock::now();

        // 显示帧信息
        print_frame_info(meta, frame_count);

        // 模拟目标检测
        int num_detections = simulate_detection(meta);
        total_detections += num_detections;

        // 记录处理耗时
        auto process_end = std::chrono::high_resolution_clock::now();
        uint64_t process_time_us = 
            std::chrono::duration_cast<std::chrono::microseconds>(
                process_end - process_start).count();
        total_process_time_us += process_time_us;

        // 定期显示统计信息（每 100 帧）
        if ((frame_count % 100) == 0) {
            printf("\n");
            printf("[统计] 已处理 %u 帧\n", frame_count);
            printf("       总检测数: %u\n", total_detections);
            printf("       平均处理时间: %.2f ms\n",
                   (double)total_process_time_us / frame_count / 1000.0);
            printf("       生产者存活: %s\n",
                   consumer.is_producer_alive(2000) ? "是" : "否");
            printf("\n");
        }

        // 更新心跳（让生产者知道我们还活着）
        consumer.update_heartbeat();
    }

    printf("\n");
    printf("========================================\n");
    printf("  统计总结\n");
    printf("========================================\n");
    printf("总帧数: %u\n", frame_count);
    printf("总检测数: %u\n", total_detections);
    if (frame_count > 0) {
        printf("平均检测数/帧: %.2f\n", (double)total_detections / frame_count);
        printf("平均处理时间: %.2f ms\n",
               (double)total_process_time_us / frame_count / 1000.0);
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    double elapsed_sec = std::chrono::duration<double>(end_time - start_time).count();
    printf("运行时长: %.2f 秒\n", elapsed_sec);
    printf("平均帧率: %.2f fps\n", frame_count / elapsed_sec);

    printf("\n[AI] 断开连接...\n");
    consumer.disconnect();

    printf("[AI] ✓ 程序退出\n");
    return 0;
}
