/**
 * 共享内存消费者测试程序
 * 从拼接框架的 GPU 共享内存读取帧
 */

#include <stdio.h>
#include <inttypes.h>
#include <unistd.h>
#include <signal.h>
#include <cuda_runtime.h>
#include "components/shm/include/stitch_ipc_consumer.h"

static volatile bool g_running = true;

void signal_handler(int sig) {
    printf("\n[消费者] 捕捉信号 %d，停止运行...\n", sig);
    g_running = false;
}

int main(int argc, char** argv) {
    printf("========================================\n");
    printf("   共享内存消费者测试 v1.0\n");
    printf("========================================\n\n");
    
    signal(SIGINT, signal_handler);
    signal(SIGTERM, signal_handler);
    
    // 参数
    uint32_t pipeline_id = 0;
    int timeout_ms = 5000;
    
    if (argc > 1) {
        pipeline_id = atoi(argv[1]);
    }
    if (argc > 2) {
        timeout_ms = atoi(argv[2]);
    }
    
    printf("[消费者] 配置参数:\n");
    printf("  • Pipeline ID: %u\n", pipeline_id);
    printf("  • 连接超时: %d ms\n\n", timeout_ms);
    
    // 创建消费者实例
    StitchIPCConsumer* consumer = new StitchIPCConsumer();
    
    // 连接到生产者
    printf("[消费者] 连接到 Pipeline %u...\n", pipeline_id);
    
    uint32_t consumer_id = 0;
    if (consumer->connect(pipeline_id, timeout_ms, &consumer_id) < 0) {
        fprintf(stderr, "[消费者ERROR] 连接失败（生产者可能未启动）\n");
        delete consumer;
        return -1;
    }
    
    printf("[消费者] ✓ 连接成功 (消费者 ID: %u)\n\n", consumer_id);
    
    // 获取配置
    uint32_t width, height;
    PixelFormat format;
    consumer->get_config(width, height, format);
    
    printf("[消费者] 生产者配置:\n");
    printf("  • 分辨率: %u x %u\n", width, height);
    printf("  • 像素格式: YUV420\n\n");
    
    // 主循环：接收帧
    printf("[消费者] 开始接收帧 (按 Ctrl-C 停止)...\n\n");
    printf("%-8s %-12s %-16s %-16s %-10s\n", 
           "帧号", "帧ID", "时间戳(us)", "GPU指针", "状态");
    printf("---------------------------------------------------------------------------\n");
    
    FrameMetadata meta;
    uint64_t frames_received = 0;
    uint64_t frames_errors = 0;
    
    while (g_running) {
        // 等待帧（超时 100ms）
        int ret = consumer->fetch_latest_frame(meta, 100);
        
        if (ret == 1) {
            // 超时
            continue;
        } else if (ret < 0) {
            fprintf(stderr, "[消费者ERROR] 获取帧失败\n");
            frames_errors++;
            break;
        }
        
        // 收到帧
        if (meta.gpu_ptr != nullptr) {
            printf("%-8" PRIu64 " %-12" PRIu64 " %-16" PRIu64 " %p ✓ OK\n",
                   frames_received, meta.frame_id, meta.pts, meta.gpu_ptr);
            frames_received++;
        } else {
            printf("[消费者WARN] 帧 " PRIu64 " 的 GPU 指针为 nullptr\n", frames_received);
            frames_errors++;
        }
        
        // 验证生产者是否还活跃（每 10 帧检查一次）
        if (frames_received % 10 == 0) {
            if (!consumer->is_producer_alive(1000)) {
                printf("[消费者] 生产者断开连接，停止接收\n");
                break;
            }
        }
        
        // 简单处理：读取 GPU 帧的前几个字节作例子（可选）
        if (meta.gpu_ptr) {
            uint8_t sample[16];
            cudaMemcpy(sample, meta.gpu_ptr, sizeof(sample), cudaMemcpyDeviceToHost);
            // 打印样本数据
            // printf("  [采样] 前16字节: ");
            // for (int i = 0; i < 16; i++) printf("%02x ", sample[i]);
            // printf("\n");
        }
    }
    
    printf("\n[消费者] 清理资源...\n");
    consumer->disconnect();
    delete consumer;
    
    printf("[消费者] ✓ 资源清理完成\n");
    printf("[消费者] 统计:\n");
    printf("  • 收到帧数: " PRIu64 "\n", frames_received);
    printf("  • 错误次数: " PRIu64 "\n", frames_errors);
    printf("[消费者] 断开连接\n\n");
    
    return 0;
}
