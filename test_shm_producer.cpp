/**
 * 共享内存生产者测试程序
 * 模拟拼接框架发布帧到 GPU 共享内存
 */

#include <stdio.h>
#include <inttypes.h>
#include <unistd.h>
#include <cuda_runtime.h>
#include <signal.h>
#include <thread>
#include <chrono>
#include <cstring>
#include "components/shm/include/stitch_ipc_producer.h"

static volatile bool g_running = true;

void signal_handler(int sig) {
    printf("\n[生产者] 捕捉信号 %d，停止运行...\n", sig);
    g_running = false;
}

int main(int argc, char** argv) {
    printf("========================================\n");
    printf("   共享内存生产者测试 v1.0\n");
    printf("========================================\n\n");
    
    signal(SIGINT, signal_handler);
    signal(SIGTERM, signal_handler);
    
    // 配置参数
    uint32_t pipeline_id = 0;
    uint32_t gpu_id = 0;
    uint32_t width = 1920;
    uint32_t height = 960;
    PixelFormat pixel_format = PixelFormat::YUV420;
    uint32_t ring_size = 4;
    
    if (argc > 1) {
        pipeline_id = atoi(argv[1]);
    }
    
    printf("[生产者] 配置参数:\n");
    printf("  • Pipeline ID: %u\n", pipeline_id);
    printf("  • GPU ID: %u\n", gpu_id);
    printf("  • 分辨率: %u x %u\n", width, height);
    printf("  • Ring Buffer 大小: %u 槽位\n", ring_size);
    printf("  • 像素格式: YUV420\n\n");
    
    // 创建生产者实例
    StitchIPCProducer* producer = new StitchIPCProducer();
    
    // 初始化 IPC
    printf("[生产者] 初始化 IPC...\n");
    if (producer->init(pipeline_id, gpu_id, width, height, pixel_format, ring_size) < 0) {
        fprintf(stderr, "[生产者ERROR] 初始化失败\n");
        delete producer;
        return -1;
    }
    printf("[生产者] ✓ IPC 初始化成功\n\n");
    
    // 分配 GPU 测试帧
    printf("[生产者] 分配 GPU 内存...\n");
    uint32_t stride_y = width;
    uint32_t stride_uv = width;
    size_t y_size = stride_y * height;
    size_t uv_size = stride_uv * (height / 2);
    
    uint8_t *gpu_y = nullptr, *gpu_uv = nullptr;
    
    if (cudaMalloc(&gpu_y, y_size) != cudaSuccess) {
        fprintf(stderr, "[生产者ERROR] GPU Y平面分配失败\n");
        return -1;
    }
    
    if (cudaMalloc(&gpu_uv, uv_size) != cudaSuccess) {
        fprintf(stderr, "[生产者ERROR] GPU UV平面分配失败\n");
        return -1;
    }
    printf("[生产者] ✓ GPU 内存分配成功 (Y: %.2f MB, UV: %.2f MB)\n\n",
           y_size / 1024.0 / 1024.0, uv_size / 1024.0 / 1024.0);
    
    // 用测试数据填充（简单的梯度模式）
    printf("[生产者] 填充 GPU 测试数据...\n");
    uint8_t* host_y = new uint8_t[y_size];
    uint8_t* host_uv = new uint8_t[uv_size];
    
    // 创建测试数据：Y平面 = 梯度，UV平面 = 常数
    for (size_t i = 0; i < y_size; i++) {
        host_y[i] = (uint8_t)((i / stride_y) % 256);  // 竖向梯度
    }
    memset(host_uv, 128, uv_size);  // UV 平面置为中性灰
    
    cudaMemcpy(gpu_y, host_y, y_size, cudaMemcpyHostToDevice);
    cudaMemcpy(gpu_uv, host_uv, uv_size, cudaMemcpyHostToDevice);
    printf("[生产者] ✓ 测试数据填充完成\n\n");
    
    delete[] host_y;
    delete[] host_uv;
    
    // 主循环：发布帧
    printf("[生产者] 开始发布帧 (按 Ctrl-C 停止)...\n\n");
    printf("%-8s %-12s %-14s %-10s %-12s\n", 
           "帧号", "发布序列号", "时间戳(ms)", "状态", "环形缓冲");
    printf("-------------------------------------------------------------\n");
    
    uint64_t frame_id = 0;
    
    while (g_running) {
        uint64_t pts = frame_id * 33;  // 模拟 30fps (33ms 间隔)
        
        // 发布帧
        int ret = producer->publish_frame(gpu_y, gpu_uv, stride_y, stride_uv, 
                                         frame_id, pts);
        
        if (ret >= 0) {
            printf("%-8" PRIu64 " %-12u %-14" PRIu64 " ✓ OK  ", frame_id, ret, pts);
            printf("%.1f%%\n", 
                   (ret % ring_size) * 100.0 / ring_size);
        } else {
            printf("%-8" PRIu64 " %-12s %-14" PRIu64 " ✗ FAIL", frame_id, "N/A", pts);
            printf(" (环形缓冲满)\n");
        }
        
        frame_id++;
        
        // 每隔 100ms 发布一帧（模拟 10fps）
        sleep(1);
    }
    
    printf("\n[生产者] 清理资源...\n");
    
    // 清理 GPU 内存
    if (gpu_y) cudaFree(gpu_y);
    if (gpu_uv) cudaFree(gpu_uv);
    
    // 清理 IPC
    producer->cleanup();
    delete producer;
    
    printf("[生产者] ✓ 资源清理完成\n");
    printf("[生产者] 已发布总计 " PRIu64 " 帧\n\n", frame_id);
    
    return 0;
}
