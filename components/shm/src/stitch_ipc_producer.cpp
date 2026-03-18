#include "stitch_ipc_producer.h"
#include <cstring>
#include <cstdio>
#include <inttypes.h>
#include <thread>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <chrono>
#include <ctime>
#include <stdexcept>

extern "C" {
#include "libavutil/common.h"
}

#define LOG_ERROR(fmt, ...) fprintf(stderr, "[ERROR] " fmt "\n", ##__VA_ARGS__)
#define LOG_INFO(fmt, ...)  fprintf(stderr, "[INFO]  " fmt "\n", ##__VA_ARGS__)
#define LOG_WARN(fmt, ...)  fprintf(stderr, "[WARN]  " fmt "\n", ##__VA_ARGS__)
#define LOG_DEBUG(fmt, ...) fprintf(stderr, "[DEBUG] " fmt "\n", ##__VA_ARGS__)

// ============================================================================
// StitchIPCProducer 实现
// ============================================================================

StitchIPCProducer::StitchIPCProducer()
    : shm_ctrl(nullptr), shm_fd(-1), gpu_stream(nullptr), initialized_(false) {
}

StitchIPCProducer::~StitchIPCProducer() {
    if (initialized_) {
        cleanup();
    }
}

uint64_t StitchIPCProducer::get_timestamp_ns() const {
    auto now = std::chrono::high_resolution_clock::now();
    auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        now.time_since_epoch()).count();
    return (uint64_t)ns;
}

int StitchIPCProducer::init(uint32_t pipeline_id, uint32_t gpu_device_id,
                            uint32_t frame_width, uint32_t frame_height,
                            PixelFormat format, uint32_t ring_size) {
    if (initialized_) {
        LOG_ERROR("Already initialized");
        return -1;
    }
    if (ring_size == 0 || ring_size > MAX_RING_SIZE) {
        LOG_ERROR("Invalid ring_size: %u", ring_size);
        return -1;
    }

    // 保存参数
    pipeline_id_ = pipeline_id;
    gpu_device_ = gpu_device_id;
    frame_width_ = frame_width;
    frame_height_ = frame_height;
    format_ = format;
    ring_size_ = ring_size;

    // 计算帧大小
    if (format == PixelFormat::YUV420) {
        frame_size_y_ = frame_width * frame_height;
        frame_size_uv_ = frame_width * frame_height / 2;
    } else {
        LOG_ERROR("Unsupported format");
        return -1;
    }

    // 创建/连接 shm
    if (create_and_attach_shm() < 0) {
        LOG_ERROR("Failed to create/attach shm");
        return -1;
    }

    // 初始化 GPU
    cudaSetDevice(gpu_device_id);
    if (cudaStreamCreate(&gpu_stream) != cudaSuccess) {
        LOG_ERROR("Failed to create CUDA stream");
        destroy_shm();
        return -1;
    }

    // 分配 GPU ring buffer
    if (allocate_gpu_ring() < 0) {
        LOG_ERROR("Failed to allocate GPU ring");
        cudaStreamDestroy(gpu_stream);
        destroy_shm();
        return -1;
    }

    // 导出 IPC 句柄到 shm
    if (export_gpu_handles_to_shm() < 0) {
        LOG_ERROR("Failed to export GPU handles");
        free_gpu_ring();
        cudaStreamDestroy(gpu_stream);
        destroy_shm();
        return -1;
    }

    // 标记初始化完成
    shm_ctrl->header.producer_pid = getpid();
    shm_ctrl->header.producer_heartbeat_ns = get_timestamp_ns();

    initialized_ = true;
    LOG_INFO("Producer initialized: pipeline=%u, gpu=%u, %ux%u, ring=%u",
             pipeline_id, gpu_device_id, frame_width, frame_height, ring_size);
    return 0;
}

int StitchIPCProducer::create_and_attach_shm() {
    // 生成 shm 名称
    char buf[64];
    snprintf(buf, sizeof(buf), "%s_%u", IPC_SHM_NAME, pipeline_id_);
    shm_name = buf;

    // 尝试打开（如果已存在则清除）
    shm_unlink(shm_name.c_str());

    // 创建新的 shm
    size_t shm_size = sizeof(SharedMemControlBlock);
    shm_fd = shm_open(shm_name.c_str(), IPC_SHM_FLAGS, IPC_SHM_MODE);
    if (shm_fd < 0) {
        LOG_ERROR("Failed to open shm: %s", strerror(errno));
        return -1;
    }

    // 扩展 shm 到指定大小
    if (ftruncate(shm_fd, shm_size) < 0) {
        LOG_ERROR("Failed to ftruncate shm");
        close(shm_fd);
        shm_unlink(shm_name.c_str());
        return -1;
    }

    // 映射到内存
    shm_ctrl = (SharedMemControlBlock*)
        mmap(nullptr, shm_size, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0);
    if (shm_ctrl == MAP_FAILED) {
        LOG_ERROR("Failed to mmap shm");
        close(shm_fd);
        shm_unlink(shm_name.c_str());
        return -1;
    }

    // 初始化 shm 内容
    memset(shm_ctrl, 0, shm_size);
    shm_ctrl->header.magic = STITCH_IPC_MAGIC;
    shm_ctrl->header.version = STITCH_IPC_VERSION;
    shm_ctrl->header.pipeline_id = pipeline_id_;
    shm_ctrl->header.gpu_device_id = gpu_device_;
    shm_ctrl->header.frame_width = frame_width_;
    shm_ctrl->header.frame_height = frame_height_;
    shm_ctrl->header.pixel_format = format_;
    shm_ctrl->header.ring_size = ring_size_;
    shm_ctrl->latest_publish_seq = 0;
    shm_ctrl->latest_slot_id = 0;
    
    // 【新增】初始化多消费者相关字段
    shm_ctrl->num_consumers = 0;
    shm_ctrl->next_consumer_id = 0;
    shm_ctrl->min_consumer_seq = 0;
    
    // 初始化消费者数组
    for (uint32_t i = 0; i < MAX_CONSUMERS; i++) {
        ConsumerState& cons = shm_ctrl->consumers[i];
        cons.consumer_id = i;
        cons.consumer_pid = 0;
        cons.consumer_seq = 0;
        cons.last_heartbeat_ns = 0;
        cons.valid_flag = 0;
        cons.frames_consumed = 0;
    }

    LOG_INFO("Created shm: %s (%zu bytes)", shm_name.c_str(), shm_size);
    return 0;
}

int StitchIPCProducer::destroy_shm() {
    if (shm_ctrl) {
        munmap(shm_ctrl, sizeof(SharedMemControlBlock));
        shm_ctrl = nullptr;
    }
    if (shm_fd >= 0) {
        close(shm_fd);
        shm_fd = -1;
    }
    if (!shm_name.empty()) {
        shm_unlink(shm_name.c_str());
    }
    return 0;
}

int StitchIPCProducer::allocate_gpu_ring() {
    gpu_ring_y.resize(ring_size_, nullptr);
    gpu_ring_uv.resize(ring_size_, nullptr);
    gpu_events.resize(ring_size_, nullptr);

    cudaError_t err;
    for (uint32_t i = 0; i < ring_size_; i++) {
        // 分配 Y 平面
        size_t y_size = (size_t)frame_width_ * frame_height_;
        err = cudaMalloc((void**)&gpu_ring_y[i], y_size);
        if (err != cudaSuccess) {
            LOG_ERROR("Failed to allocate gpu_ring_y[%u]: %s", i, cudaGetErrorString(err));
            return -1;
        }

        // 分配 UV 平面
        size_t uv_size = (size_t)frame_width_ * frame_height_ / 2;
        err = cudaMalloc((void**)&gpu_ring_uv[i], uv_size);
        if (err != cudaSuccess) {
            LOG_ERROR("Failed to allocate gpu_ring_uv[%u]: %s", i, cudaGetErrorString(err));
            return -1;
        }

        // 创建事件（必须使用 cudaEventDisableTiming 才能使用 IPC）
        err = cudaEventCreate(&gpu_events[i], cudaEventDisableTiming);
        if (err != cudaSuccess) {
            LOG_ERROR("Failed to create event[%u]: %s", i, cudaGetErrorString(err));
            return -1;
        }
    }

    LOG_INFO("Allocated GPU ring: %u slots, Y=%.1f MB each, UV=%.1f MB each",
             ring_size_,
             (float)(frame_width_ * frame_height_) / (1024 * 1024),
             (float)(frame_width_ * frame_height_ / 2) / (1024 * 1024));
    
    // 【同步】确保所有 GPU 操作完成后再导出 IPC 句柄
    cudaDeviceSynchronize();
    
    return 0;
}

int StitchIPCProducer::free_gpu_ring() {
    for (uint32_t i = 0; i < ring_size_; i++) {
        if (gpu_ring_y[i]) {
            cudaFree(gpu_ring_y[i]);
            gpu_ring_y[i] = nullptr;
        }
        if (gpu_ring_uv[i]) {
            cudaFree(gpu_ring_uv[i]);
            gpu_ring_uv[i] = nullptr;
        }
        if (gpu_events[i]) {
            cudaEventDestroy(gpu_events[i]);
            gpu_events[i] = nullptr;
        }
    }
    return 0;
}

int StitchIPCProducer::export_gpu_handles_to_shm() {
    // 【关键修复】确保在正确的 GPU 上下文中执行
    cudaSetDevice(gpu_device_);
    
    cudaError_t err;
    for (uint32_t i = 0; i < ring_size_; i++) {
        SlotMetadata* slot = &shm_ctrl->slots[i];
        slot->slot_id = i;

        // 导出 Y 平面内存句柄
        err = cudaIpcGetMemHandle(&slot->gpu_mem_handle, gpu_ring_y[i]);
        if (err != cudaSuccess) {
            LOG_ERROR("Failed to get IPC mem handle for Y[%u]: %s", i, cudaGetErrorString(err));
            return -1;
        }

        // 【移除】不导出事件句柄（CUDA IPC 事件在某些驱动版本不支持）
        // 改为消费端创建本地事件，用于同步
        // 为了向后兼容，填入默认值（消费端会忽略）
        memset(&slot->gpu_event_handle, 0, sizeof(slot->gpu_event_handle));
    }

    LOG_INFO("Exported GPU IPC handles to shm (only memory, events managed locally)");
    return 0;
}

uint32_t StitchIPCProducer::get_next_slot_id(uint64_t frame_id) {
    // 简单的轮转策略
    return frame_id % ring_size_;
}

int StitchIPCProducer::publish_frame(uint8_t* gpu_frame_y, uint8_t* gpu_frame_uv,
                                     uint32_t stride_y, uint32_t stride_uv,
                                     uint64_t frame_id, uint64_t pts) {
    if (!initialized_) {
        LOG_ERROR("Not initialized");
        return -1;
    }

    // 【新增】验证帧指针有效性（修复：发现 nullptr 导致的 CUDA 错误）
    if (!gpu_frame_y || !gpu_frame_uv) {
        LOG_ERROR("Invalid frame pointers (frame_id=%" PRIu64 "): gpu_frame_y=%p, gpu_frame_uv=%p",
                  frame_id, (void*)gpu_frame_y, (void*)gpu_frame_uv);
        return -1;
    }

    // 【新增】验证帧大小
    if (frame_size_y_ == 0 || frame_size_uv_ == 0) {
        LOG_ERROR("Invalid frame sizes (frame_id=%" PRIu64 "): Y=%zu bytes, UV=%zu bytes",
                  frame_id, frame_size_y_, frame_size_uv_);
        return -1;
    }

    // 【新增】诊断日志（前 10 帧输出详细信息，帮助排查问题）
    if (frame_id < 10) {
        LOG_INFO("publish_frame diagnostic: id=%" PRIu64 " | Y:(ptr=%p, size=%" PRIu64 " bytes, stride=%u) | "
                 "UV:(ptr=%p, size=%" PRIu64 " bytes, stride=%u)",
                 frame_id, (void*)gpu_frame_y, (uint64_t)frame_size_y_, stride_y,
                 (void*)gpu_frame_uv, (uint64_t)frame_size_uv_, stride_uv);
    }

    // 【新增】定期更新最慢消费者进度（每 100 帧检查一次）
    if ((frame_id % 100) == 0) {
        update_min_consumer_seq();
        cleanup_dead_consumers();
    }

    // 【新增】检查 ring buffer 是否有足够空间（基于最慢消费者）
    uint64_t min_seq = shm_ctrl->min_consumer_seq;
    uint64_t max_usable_id = min_seq + ring_size_;
    if (frame_id >= max_usable_id) {
        // Ring buffer 满了，需要等待最慢消费者追上
        // 为了不阻塞生产者，我们设置一个超时
        uint64_t wait_start = get_timestamp_ns();
        while (frame_id >= max_usable_id && (get_timestamp_ns() - wait_start) < 1000000000ULL) {
            // 等待 1 毫秒后重试
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            update_min_consumer_seq();
            min_seq = shm_ctrl->min_consumer_seq;
            max_usable_id = min_seq + ring_size_;
        }
        
        if (frame_id >= max_usable_id) {
            LOG_WARN("Ring buffer full (frame_id=%" PRIu64 ", min_consumer_seq=%" PRIu64 ", ring_size=%u). "
                     "Proceeding anyway (may overwrite old frame).",
                     frame_id, min_seq, ring_size_);
        }
    }

    uint32_t slot_id = get_next_slot_id(frame_id);
    SlotMetadata* slot = &shm_ctrl->slots[slot_id];

    // 标记为"正在写入"
    slot->ready_flag = 0;

    // 【改进】按行复制以处理源数据可能有的 stride  
    // 如果 stride != frame_width，说明源数据每行有填充，需要分行复制
    cudaError_t err;
    
    uint8_t* dst_y = gpu_ring_y[slot_id];
    uint8_t* src_y = gpu_frame_y;
    uint8_t* dst_uv = gpu_ring_uv[slot_id];  
    uint8_t* src_uv = gpu_frame_uv;
    
    // 拷贝 Y 平面
    if (stride_y == frame_width_) {
        // 如果没有 stride 差异，直接线性复制整个平面
        err = cudaMemcpyAsync(
            dst_y, src_y, frame_size_y_,
            cudaMemcpyDeviceToDevice, gpu_stream);
    } else {
        // 有 stride：按行复制
        // 使用最小值，防止越界：min(stride_y, frame_width_)
        uint32_t copy_width = (stride_y < frame_width_) ? stride_y : frame_width_;
        for (uint32_t row = 0; row < frame_height_; ++row) {
            err = cudaMemcpyAsync(
                dst_y + row * frame_width_,
                src_y + row * stride_y,
                copy_width,
                cudaMemcpyDeviceToDevice, gpu_stream);
            if (err != cudaSuccess) break;
        }
    }
    if (err != cudaSuccess) {
        LOG_ERROR("Failed to copy Y plane: %s", cudaGetErrorString(err));
        return -1;
    }

    // 拷贝 UV 平面（YUV420: height/2 行）
    uint32_t uv_height = frame_height_ / 2;
    uint32_t uv_row_bytes = frame_width_;  
    
    if (stride_uv == uv_row_bytes) {
        // 无 stride 差异
        err = cudaMemcpyAsync(
            dst_uv, src_uv, frame_size_uv_,
            cudaMemcpyDeviceToDevice, gpu_stream);
    } else {
        // 有 stride差异：按行复制，但限制复制大小防止越界
        // UV 实际行宽 = min(stride_uv, uv_row_bytes)
        uint32_t copy_width = (stride_uv < uv_row_bytes) ? stride_uv : uv_row_bytes;
        
        // 同时也要检查目标缓冲是否足够
        // 目标大小 = frame_size_uv_ = uv_height * uv_row_bytes
        // 如果源的 stride_uv 很大，可能导致越界
        uint32_t safe_uv_height = frame_size_uv_ / copy_width;
        if (safe_uv_height < uv_height) {
            LOG_WARN("UV buffer overflow risk: expected %u rows, can only fit %u rows (stride_uv=%u, row_bytes=%u)",
                     uv_height, safe_uv_height, stride_uv, uv_row_bytes);
            uv_height = safe_uv_height;  // 限制行数
        }
        
        for (uint32_t row = 0; row < uv_height; ++row) {
            err = cudaMemcpyAsync(
                dst_uv + row * uv_row_bytes,
                src_uv + row * stride_uv,
                copy_width,
                cudaMemcpyDeviceToDevice, gpu_stream);
            if (err != cudaSuccess) {
                LOG_ERROR("Failed to copy UV plane row %u: %s", row, cudaGetErrorString(err));
                return -1;
            }
        }
    }
    if (err != cudaSuccess) {
        LOG_ERROR("Failed to copy UV plane: %s", cudaGetErrorString(err));
        return -1;
    }

    // 在此 stream 上记录事件
    err = cudaEventRecord(gpu_events[slot_id], gpu_stream);
    if (err != cudaSuccess) {
        LOG_ERROR("Failed to record event: %s", cudaGetErrorString(err));
        return -1;
    }

    // 等待 stream 上的操作完成
    err = cudaStreamSynchronize(gpu_stream);
    if (err != cudaSuccess) {
        LOG_ERROR("Stream sync failed: %s", cudaGetErrorString(err));
        return -1;
    }

    // 更新元数据（注意：最后再更新 ready 标记，确保消费者读到完整数据）
    slot->frame_id = frame_id;
    slot->pts = pts;
    slot->stride_y = stride_y;
    slot->stride_uv = stride_uv;
    slot->timestamp_ns = get_timestamp_ns();

    // 发布序号递增（这是"这帧已经发布"的标记）
    uint64_t new_seq = __sync_add_and_fetch(&shm_ctrl->latest_publish_seq, 1);
    slot->publish_seq = new_seq;

    // 最后标记为"数据就绪"（内存屏障确保顺序）
    __sync_synchronize();
    slot->ready_flag = 1;

    // 更新全局最新 slot
    __sync_lock_test_and_set(&shm_ctrl->latest_slot_id, slot_id);

    // 更新心跳
    shm_ctrl->header.producer_heartbeat_ns = get_timestamp_ns();
    __sync_add_and_fetch(&shm_ctrl->total_frames_published, 1);

    return 0;
}

void StitchIPCProducer::cleanup() {
    if (!initialized_) return;

    LOG_INFO("Producer cleaning up...");

    free_gpu_ring();
    if (gpu_stream) {
        cudaStreamDestroy(gpu_stream);
        gpu_stream = nullptr;
    }
    destroy_shm();

    initialized_ = false;
    LOG_INFO("Producer cleanup done");
}

uint32_t StitchIPCProducer::get_total_published() const {
    return shm_ctrl ? shm_ctrl->total_frames_published : 0;
}

uint32_t StitchIPCProducer::get_total_dropped() const {
    return shm_ctrl ? shm_ctrl->total_frames_dropped : 0;
}

uint64_t StitchIPCProducer::get_latest_seq() const {
    return shm_ctrl ? shm_ctrl->latest_publish_seq : 0;
}

// ============================================================================
// 【新增】多消费者支持方法
// ============================================================================

void StitchIPCProducer::update_min_consumer_seq() {
    if (!shm_ctrl) return;

    uint64_t now_ns = get_timestamp_ns();
    uint64_t min_seq = UINT64_MAX;
    const uint32_t HEARTBEAT_TIMEOUT_NS = 5000000000ULL;  // 5 秒超时

    // 扫描所有消费者，找出最小消费序列号
    for (uint32_t i = 0; i < MAX_CONSUMERS; i++) {
        ConsumerState& cons = shm_ctrl->consumers[i];

        // 检查消费者是否有效
        if (!cons.valid_flag) {
            continue;
        }

        // 检查消费者是否还活着
        uint64_t heartbeat_age = now_ns - cons.last_heartbeat_ns;
        if (heartbeat_age > HEARTBEAT_TIMEOUT_NS) {
            LOG_WARN("Consumer %u (pid=%u) dead (heartbeat_age=%.1f s), marking invalid",
                     cons.consumer_id, cons.consumer_pid,
                     (double)heartbeat_age / 1e9);
            cons.valid_flag = 0;
            continue;
        }

        // 更新最小值
        if (cons.consumer_seq < min_seq) {
            min_seq = cons.consumer_seq;
        }
    }

    // 如果没有有效消费者，使用全局发布序列
    if (min_seq == UINT64_MAX) {
        min_seq = shm_ctrl->latest_publish_seq;
    }

    // 原子地更新最小消费序列号
    __sync_lock_test_and_set(&shm_ctrl->min_consumer_seq, min_seq);
}

uint32_t StitchIPCProducer::cleanup_dead_consumers(uint32_t heartbeat_timeout_ms) {
    if (!shm_ctrl) return 0;

    uint64_t now_ns = get_timestamp_ns();
    uint64_t timeout_ns = (uint64_t)heartbeat_timeout_ms * 1000000ULL;
    uint32_t cleaned_count = 0;

    for (uint32_t i = 0; i < MAX_CONSUMERS; i++) {
        ConsumerState& cons = shm_ctrl->consumers[i];

        if (!cons.valid_flag) {
            continue;
        }

        uint64_t heartbeat_age = now_ns - cons.last_heartbeat_ns;
        if (heartbeat_age > timeout_ns) {
            LOG_INFO("Cleaning up dead consumer %u (pid=%u, age=%.1f s)",
                     cons.consumer_id, cons.consumer_pid,
                     (double)heartbeat_age / 1e9);
            cons.valid_flag = 0;
            cleaned_count++;
        }
    }

    return cleaned_count;
}

uint32_t StitchIPCProducer::get_active_consumer_count() const {
    if (!shm_ctrl) return 0;

    uint32_t count = 0;
    for (uint32_t i = 0; i < MAX_CONSUMERS; i++) {
        if (shm_ctrl->consumers[i].valid_flag) {
            count++;
        }
    }
    return count;
}
