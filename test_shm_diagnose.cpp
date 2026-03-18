/**
 * 简化版共享内存测试 - 诊断段错误
 */

#include <stdio.h>
#include <unistd.h>
#include <signal.h>
#include "components/shm/include/stitch_ipc_consumer.h"

static volatile bool g_running = true;

void signal_handler(int sig) {
    printf("[诊断] 捕捉信号 %d\n", sig);
    g_running = false;
}

int main(int argc, char** argv) {
    signal(SIGINT, signal_handler);
    
    uint32_t pipeline_id = 0;
    if (argc > 1) pipeline_id = atoi(argv[1]);
    
    printf("[诊断] 测试消费者连接\n");
    printf("[诊断] Pipeline ID: %u\n\n", pipeline_id);
    
    StitchIPCConsumer* consumer = new StitchIPCConsumer();
    
    printf("[诊断] 步骤 1: 创建消费者对象... OK\n");
    
    printf("[诊断] 步骤 2: 尝试连接...\n");
    uint32_t consumer_id = 0;
    int ret = consumer->connect(pipeline_id, 5000, &consumer_id);
    
    if (ret < 0) {
        printf("[ERROR] 连接失败: 返回值 %d\n", ret);
        delete consumer;
        return 1;
    }
    
    printf("[诊断] 步骤 2: 连接成功 (消费者 ID: %u)\n\n", consumer_id);
    
    printf("[诊断] 步骤 3: 等待帧...\n");
    
    FrameMetadata meta;
    
    for (int i = 0; i < 3; i++) {
        printf("[诊断]   等待帧 %d...\n", i);
        
        int ret = consumer->fetch_latest_frame(meta, 1000);
        
        if (ret == 1) {
            printf("[诊断]   超时\n");
        } else if (ret < 0) {
            printf("[ERROR] 获取帧失败: 返回值 %d\n", ret);
            break;
        } else {
            printf("[诊断]   收到帧 %lu, pts=%lu\n", meta.frame_id, meta.pts);
        }
    }
    
    printf("\n[诊断] 步骤 4: 断开连接...\n");
    consumer->disconnect();
    printf("[诊断] 步骤 4: 断开成功\n");
    
    printf("[诊断] 步骤 5: 清理资源...\n");
    delete consumer;
    printf("[诊断] 步骤 5: 清理成功\n\n");
    
    printf("[诊断] 测试完成 ✓\n");
    return 0;
}
