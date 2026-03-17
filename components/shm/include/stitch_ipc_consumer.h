#pragma once

#ifndef STITCH_IPC_CONSUMER_H
#define STITCH_IPC_CONSUMER_H

#include "stitch_ipc_common.h"
#include <vector>
#include <string>
#include <cuda_runtime.h>

/**
 * @class StitchIPCConsumer
 * @brief 检测/跟踪进程使用：连接 IPC 通道、拉取拼接帧
 * 
 * 使用流程：
 * 1. connect(pipeline_id) - 连接到拼接进程的 IPC 通道
 * 2. 每帧调用 fetch_latest_frame(...) 或 wait_frame_ready(...)
 * 3. 用返回的 gpu_ptr 在 GPU 上做推理
 * 4. disconnect() - 断开连接
 */
class StitchIPCConsumer {
public:
    StitchIPCConsumer();
    ~StitchIPCConsumer();
    
    /**
     * 连接到拼接进程的 IPC 通道
     * @param pipeline_id - 要访问的 pipeline 标识
     * @param timeout_ms - 等待生产者出现的超时时间（毫秒）
     * @param out_consumer_id - 【新增】返回分配给该消费者的 ID (0-3)
     * @return 0 成功，<0 失败
     */
    int connect(uint32_t pipeline_id, int timeout_ms = 5000,
                uint32_t* out_consumer_id = nullptr);
    
    /**
     * 获取最新可读的帧
     * 采用"丢弃旧帧，保持最新"策略（适合检测/跟踪）
     * @param meta - 出参，帧元数据和 GPU 指针
     * @param timeout_ms - 等待新帧的超时时间
     * @return 0 成功获取，1 无新帧（超时），<0 出错
     */
    int fetch_latest_frame(FrameMetadata& meta, int timeout_ms = 100);
    
    /**
     * 同步等待下一帧可读
     * @param timeout_ms - 超时时间（毫秒）
     * @return 0 帧就绪，1 超时，<0 出错
     */
    int wait_frame_ready(int timeout_ms = 100);
    
    /**
     * 断开连接（调用后不能再 fetch）
     */
    void disconnect();
    
    /**
     * 【新增】更新心跳（即使没消费新帧，也要定期调用）
     * 让生产者知道该消费者还活着，用于故障检测
     */
    void update_heartbeat();
    
    /**
     * 【新增】获取该消费者的 ID
     */
    uint32_t get_consumer_id() const { return consumer_id_; }
    
    /**
     * 获取管道配置信息
     */
    void get_config(uint32_t& width, uint32_t& height, 
                    PixelFormat& format) const;
    
    /**
     * 获取生产者状态
     * @return true 生产者存活，false 可能已挂掉
     */
    bool is_producer_alive(int heartbeat_timeout_ms = 1000) const;
    
private:
    // shm 相关
    int attach_shm(uint32_t pipeline_id, int timeout_ms);
    void detach_shm();
    
    // IPC 句柄导入
    int import_gpu_handles();
    void unimport_gpu_handles();
    
    // 工具函数
    uint64_t get_timestamp_ns() const;
    int wait_producer_ready(int timeout_ms);
    
    // 成员变量
    SharedMemControlBlock* shm_ctrl;  // 指向共享内存
    int shm_fd;                       // shm fd
    std::string shm_name;
    
    // 【新增】多消费者相关
    uint32_t consumer_id_;            // 该消费者的 ID (0-3)
    uint64_t my_consumer_seq_;        // 该消费者消费到的帧序列号
    
    uint32_t ring_size_;
    uint32_t frame_size_y_;
    uint32_t frame_size_uv_;
    
    // 导入的 GPU 资源
    std::vector<uint8_t*> imported_gpu_ptrs_y;
    std::vector<uint8_t*> imported_gpu_ptrs_uv;
    std::vector<cudaEvent_t> imported_events;
    
    // 消费者自己的读状态
    uint64_t last_read_seq_;
    uint32_t last_read_slot_;
    
    bool connected_;
};

#endif // STITCH_IPC_CONSUMER_H
