#pragma once

#ifndef STITCH_IPC_PRODUCER_H
#define STITCH_IPC_PRODUCER_H

#include "stitch_ipc_common.h"
#include <string>
#include <vector>
#include <cuda_runtime.h>

/**
 * @class StitchIPCProducer
 * @brief 拼接进程使用：初始化 IPC 通道、发布拼接帧
 * 
 * 使用流程：
 * 1. init(...) - 创建 shm + GPU ring buffer
 * 2. 每帧调用 publish_frame(...)
 * 3. cleanup() - 销毁资源
 */
class StitchIPCProducer {
public:
    StitchIPCProducer();
    ~StitchIPCProducer();
    
    /**
     * 初始化 IPC 通道
     * @param pipeline_id - pipeline 标识
     * @param gpu_device_id - 使用的 GPU 设备号
     * @param frame_width - 拼接图宽
     * @param frame_height - 拼接图高
     * @param format - 像素格式
     * @param ring_size - ring buffer 大小（推荐 4-8）
     * @return 0 成功，<0 失败
     */
    int init(uint32_t pipeline_id, uint32_t gpu_device_id,
             uint32_t frame_width, uint32_t frame_height,
             PixelFormat format, uint32_t ring_size = 4);
    
    /**
     * 发布一帧拼接结果
     * 该帧数据必须在 GPU 上，且不能在下一帧发布前被释放
     * @param gpu_frame - CUDA GPU 帧指针（AVFrame 或自定义格式）
     * @param frame_id - 全局帧号
     * @param pts - 帧时间戳（微秒）
     * @return 0 成功，<0 失败
     */
    int publish_frame(uint8_t* gpu_frame_y, uint8_t* gpu_frame_uv,
                      uint32_t stride_y, uint32_t stride_uv,
                      uint64_t frame_id, uint64_t pts);
    
    /**
     * 清理资源（进程退出时调用）
     */
    void cleanup();
    
    /**
     * 获取当前统计信息
     */
    uint32_t get_total_published() const;
    uint32_t get_total_dropped() const;
    uint64_t get_latest_seq() const;
    
    /**
     * 【新增】更新最慢消费者的消费序列号
     * 生产者定期调用此方法以计算 min_consumer_seq
     * 这样可以确保 ring buffer 有足够空间而不会覆盖未消费的帧
     */
    void update_min_consumer_seq();
    
    /**
     * 【新增】清理死亡消费者（心跳超时）
     * @param heartbeat_timeout_ms - 心跳超时时间（毫秒）
     * @return 被清理的消费者数
     */
    uint32_t cleanup_dead_consumers(uint32_t heartbeat_timeout_ms = 5000);
    
    /**
     * 【新增】获取活跃消费者数
     */
    uint32_t get_active_consumer_count() const;
    
private:
    // POSIX shm 相关
    int create_and_attach_shm();
    int destroy_shm();
    
    // GPU ring buffer 相关
    int allocate_gpu_ring();
    int free_gpu_ring();
    int export_gpu_handles_to_shm();
    
    // 工具函数
    uint64_t get_timestamp_ns() const;
    uint32_t get_next_slot_id(uint64_t frame_id);
    
    // 成员变量
    SharedMemControlBlock* shm_ctrl;  // 指向共享内存
    int shm_fd;                       // 共享内存文件描述符
    std::string shm_name;             // shm 名称
    
    uint32_t pipeline_id_;
    uint32_t gpu_device_;
    uint32_t frame_width_;
    uint32_t frame_height_;
    uint32_t frame_size_y_;           // Y 平面总大小
    uint32_t frame_size_uv_;          // UV 平面总大小
    PixelFormat format_;
    uint32_t ring_size_;
    
    // GPU ring buffer
    std::vector<uint8_t*> gpu_ring_y;   // 每个槽位 Y 平面
    std::vector<uint8_t*> gpu_ring_uv;  // 每个槽位 UV 平面
    std::vector<cudaEvent_t> gpu_events; // 每个槽位对应事件
    cudaStream_t gpu_stream;
    
    bool initialized_;
};

#endif // STITCH_IPC_PRODUCER_H
