#include "stitch_ipc_consumer.h"
#include <cstring>
#include <cstdio>
#include <inttypes.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <chrono>
#include <thread>
#include <cerrno>

#define LOG_ERROR(fmt, ...) fprintf(stderr, "[ERROR] " fmt "\n", ##__VA_ARGS__)
#define LOG_INFO(fmt, ...)  fprintf(stderr, "[INFO]  " fmt "\n", ##__VA_ARGS__)
#define LOG_WARN(fmt, ...)  fprintf(stderr, "[WARN]  " fmt "\n", ##__VA_ARGS__)
#define LOG_DEBUG(fmt, ...) fprintf(stderr, "[DEBUG] " fmt "\n", ##__VA_ARGS__)

// ============================================================================
// StitchIPCConsumer 实现
// ============================================================================

StitchIPCConsumer::StitchIPCConsumer()
    : shm_ctrl(nullptr), shm_fd(-1), ring_size_(0),
      frame_size_y_(0), frame_size_uv_(0),
      last_read_seq_(0), last_read_slot_(0), connected_(false) {
}

StitchIPCConsumer::~StitchIPCConsumer() {
    if (connected_) {
        disconnect();
    }
}

uint64_t StitchIPCConsumer::get_timestamp_ns() const {
    auto now = std::chrono::high_resolution_clock::now();
    auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        now.time_since_epoch()).count();
    return (uint64_t)ns;
}

int StitchIPCConsumer::wait_producer_ready(int timeout_ms) {
    uint64_t start_time_ms = get_timestamp_ns() / 1000000;
    
    while (true) {
        if (shm_ctrl && shm_ctrl->header.magic == STITCH_IPC_MAGIC) {
            // 检查生产者 PID
            if (shm_ctrl->header.producer_pid > 0) {
                LOG_INFO("Producer found: PID %d", shm_ctrl->header.producer_pid);
                return 0;
            }
        }

        uint64_t elapsed_ms = (get_timestamp_ns() / 1000000) - start_time_ms;
        if (elapsed_ms > (uint64_t)timeout_ms) {
            LOG_ERROR("Timeout waiting for producer");
            return 1;
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

int StitchIPCConsumer::attach_shm(uint32_t pipeline_id, int timeout_ms) {
    // 生成 shm 名称
    char buf[64];
    snprintf(buf, sizeof(buf), "%s_%u", IPC_SHM_NAME, pipeline_id);
    shm_name = buf;

    // 等待生产者创建 shm
    uint64_t start_time_ms = get_timestamp_ns() / 1000000;
    size_t shm_size = sizeof(SharedMemControlBlock);

    while (true) {
        shm_fd = shm_open(shm_name.c_str(), O_RDWR, 0);
        if (shm_fd >= 0) {
            break;  // shm exists
        }

        uint64_t elapsed_ms = (get_timestamp_ns() / 1000000) - start_time_ms;
        if (elapsed_ms > (uint64_t)timeout_ms) {
            LOG_ERROR("Timeout waiting for shm: %s", shm_name.c_str());
            return -1;
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    // 映射到内存
    shm_ctrl = (SharedMemControlBlock*)
        mmap(nullptr, shm_size, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0);
    if (shm_ctrl == MAP_FAILED) {
        LOG_ERROR("Failed to mmap shm: %s", strerror(errno));
        close(shm_fd);
        shm_fd = -1;
        return -1;
    }

    // 验证 magic 和 version
    if (shm_ctrl->header.magic != STITCH_IPC_MAGIC) {
        LOG_ERROR("Invalid magic in shm");
        detach_shm();
        return -1;
    }
    if (shm_ctrl->header.version != STITCH_IPC_VERSION) {
        LOG_ERROR("Version mismatch: expected %u, got %u",
                  STITCH_IPC_VERSION, shm_ctrl->header.version);
        detach_shm();
        return -1;
    }

    ring_size_ = shm_ctrl->header.ring_size;
    frame_size_y_ = shm_ctrl->header.frame_width * shm_ctrl->header.frame_height;
    frame_size_uv_ = frame_size_y_ / 2;

    LOG_INFO("Attached shm: %s, ring_size=%u, %ux%u",
             shm_name.c_str(), ring_size_,
             shm_ctrl->header.frame_width, shm_ctrl->header.frame_height);

    return 0;
}

void StitchIPCConsumer::detach_shm() {
    if (shm_ctrl) {
        munmap(shm_ctrl, sizeof(SharedMemControlBlock));
        shm_ctrl = nullptr;
    }
    if (shm_fd >= 0) {
        close(shm_fd);
        shm_fd = -1;
    }
}

int StitchIPCConsumer::import_gpu_handles() {
    cudaError_t err;
    int gpu_id = (int)shm_ctrl->header.gpu_device_id;

    // 设置 GPU
    err = cudaSetDevice(gpu_id);
    if (err != cudaSuccess) {
        LOG_ERROR("Failed to set GPU device %d: %s", gpu_id, cudaGetErrorString(err));
        return -1;
    }

    imported_gpu_ptrs_y.resize(ring_size_);
    imported_gpu_ptrs_uv.resize(ring_size_);
    imported_events.resize(ring_size_);

    // 导入每个 slot 的句柄
    for (uint32_t i = 0; i < ring_size_; i++) {
        SlotMetadata* slot = &shm_ctrl->slots[i];

        // 导入内存
        // 注意：为了演示简洁，这里只导入了 Y 平面的 mem handle
        // 实际应该 Y/UV 都导入或合并为一个大 handle
        err = cudaIpcOpenMemHandle((void**)&imported_gpu_ptrs_y[i],
                                   slot->gpu_mem_handle,
                                   cudaIpcMemLazyEnablePeerAccess);
        if (err != cudaSuccess) {
            LOG_ERROR("Failed to open IPC mem handle[%u]: %s", i, cudaGetErrorString(err));
            return -1;
        }

        // 【修改】事件句柄导入（如果失败则跳过，因为生产端可能未导出）
        // 改为消费端创建本地事件用于同步
        imported_events[i] = nullptr;  // 设为 nullptr，表示不使用 IPC 事件
        
        // 创建本地事件用于同步（如果需要）
        err = cudaEventCreate(&imported_events[i], cudaEventDisableTiming);
        if (err != cudaSuccess) {
            LOG_WARN("Failed to create local event[%u] for sync: %s", i, cudaGetErrorString(err));
            imported_events[i] = nullptr;
        }
    }

    LOG_INFO("Imported %u GPU IPC handles (events managed locally)", ring_size_);
    return 0;
}

void StitchIPCConsumer::unimport_gpu_handles() {
    for (uint32_t i = 0; i < ring_size_; i++) {
        if (imported_gpu_ptrs_y[i]) {
            cudaIpcCloseMemHandle(imported_gpu_ptrs_y[i]);
            imported_gpu_ptrs_y[i] = nullptr;
        }
        if (imported_events[i]) {
            cudaEventDestroy(imported_events[i]);
            imported_events[i] = nullptr;
        }
    }
}

int StitchIPCConsumer::connect(uint32_t pipeline_id, int timeout_ms,
                               uint32_t* out_consumer_id) {
    if (connected_) {
        LOG_ERROR("Already connected");
        return -1;
    }

    // attach shm
    if (attach_shm(pipeline_id, timeout_ms) < 0) {
        LOG_ERROR("Failed to attach shm");
        return -1;
    }

    // 等待生产者就绪
    if (wait_producer_ready(timeout_ms) < 0) {
        LOG_ERROR("Failed to wait for producer");
        detach_shm();
        return -1;
    }

    // 导入 GPU 句柄
    if (import_gpu_handles() < 0) {
        LOG_ERROR("Failed to import GPU handles");
        detach_shm();
        return -1;
    }

    // 【新增】在消费者数组中注册自己
    pid_t my_pid = getpid();
    uint64_t now_ns = get_timestamp_ns();
    uint32_t my_id = UINT32_MAX;
    
    // 验证 consumers 数组指针有效性
    if (!shm_ctrl || (void*)shm_ctrl->consumers == nullptr) {
        LOG_ERROR("Invalid consumers array pointer");
        detach_shm();
        return -1;
    }
    
    // 尝试找一个空槽位并原子地占有它
    uint64_t deadline_ns = now_ns + (uint64_t)timeout_ms * 1000000ULL;
    
    while (my_id == UINT32_MAX && get_timestamp_ns() < deadline_ns) {
        for (uint32_t i = 0; i < MAX_CONSUMERS; i++) {
            // 防御性检查：确保数组索引有效
            if (i >= MAX_CONSUMERS) {
                LOG_ERROR("Consumer index out of bounds: %u >= %u", i, MAX_CONSUMERS);
                continue;
            }
            
            ConsumerState& cons = shm_ctrl->consumers[i];
            
            if (!cons.valid_flag) {
                // 尝试原子地占据这个槽位
                uint32_t expected = 0;
                if (__sync_bool_compare_and_swap(&cons.valid_flag, 0, 1)) {
                    // 成功占据！初始化消费者状态
                    cons.consumer_id = i;
                    cons.consumer_pid = my_pid;
                    cons.consumer_seq = shm_ctrl->latest_publish_seq;  // 从最新发布序列开始
                    cons.last_heartbeat_ns = now_ns;
                    cons.frames_consumed = 0;
                    
                    my_id = i;
                    __sync_add_and_fetch(&shm_ctrl->num_consumers, 1);
                    
                    LOG_INFO("Consumer registered: id=%u, pid=%u, seq=%" PRIu64,
                             i, my_pid, cons.consumer_seq);
                    break;
                }
            }
        }
        
        if (my_id == UINT32_MAX) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    }
    
    if (my_id == UINT32_MAX) {
        LOG_ERROR("Failed to register consumer: no free slots or timeout");
        detach_shm();
        return -1;
    }
    
    consumer_id_ = my_id;
    my_consumer_seq_ = shm_ctrl->consumers[my_id].consumer_seq;

    connected_ = true;
    
    if (out_consumer_id) {
        *out_consumer_id = my_id;
    }
    
    LOG_INFO("Consumer connected to pipeline %u (consumer_id=%u)", pipeline_id, my_id);
    return 0;
}

int StitchIPCConsumer::wait_frame_ready(int timeout_ms) {
    if (!connected_) {
        LOG_ERROR("Not connected");
        return -1;
    }

    uint64_t start_time_ms = get_timestamp_ns() / 1000000;

    // 轮询最新 seq 变化
    uint64_t last_seq = shm_ctrl->latest_publish_seq;

    while (true) {
        uint64_t current_seq = __sync_fetch_and_add(&shm_ctrl->latest_publish_seq, 0);

        if (current_seq > last_seq) {
            // 新帧发布了
            return 0;
        }

        uint64_t elapsed_ms = (get_timestamp_ns() / 1000000) - start_time_ms;
        if (elapsed_ms > (uint64_t)timeout_ms) {
            return 1;  // timeout
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

int StitchIPCConsumer::fetch_latest_frame(FrameMetadata& meta, int timeout_ms) {
    if (!connected_) {
        LOG_ERROR("Not connected");
        return -1;
    }

    // 等待新帧
    if (wait_frame_ready(timeout_ms) != 0) {
        return 1;  // timeout
    }

    // 获取最新 slot
    uint32_t latest_slot = shm_ctrl->latest_slot_id;
    SlotMetadata* slot = &shm_ctrl->slots[latest_slot];

    // 验证数据就绪
    if (!slot->ready_flag) {
        LOG_ERROR("Slot %u data not ready", latest_slot);
        return -1;
    }

    // 等待 GPU event 完成（确保数据写入完成）
    if (imported_events[latest_slot] != nullptr) {
        cudaError_t err = cudaEventSynchronize(imported_events[latest_slot]);
        if (err != cudaSuccess) {
            LOG_ERROR("Failed to sync event: %s", cudaGetErrorString(err));
            return -1;
        }
    }

    // 填充元数据
    meta.frame_id = slot->frame_id;
    meta.pts = slot->pts;
    meta.width = shm_ctrl->header.frame_width;
    meta.height = shm_ctrl->header.frame_height;
    meta.stride_y = slot->stride_y;
    meta.stride_uv = slot->stride_uv;
    meta.format = shm_ctrl->header.pixel_format;
    meta.gpu_ptr = imported_gpu_ptrs_y[latest_slot];  // Y 平面指针

    // 更新消费者状态
    last_read_seq_ = slot->publish_seq;
    last_read_slot_ = latest_slot;
    
    // 【新增】更新消费者数组中该消费者的进度和心跳
    if (consumer_id_ != UINT32_MAX) {
        ConsumerState& my_state = shm_ctrl->consumers[consumer_id_];
        my_state.consumer_seq = slot->frame_id;  // ← 告诉生产者我消费到哪里了
        my_state.last_heartbeat_ns = get_timestamp_ns();
        my_state.frames_consumed++;
    }

    return 0;
}

void StitchIPCConsumer::disconnect() {
    if (!connected_) return;

    LOG_INFO("Consumer disconnecting...");

    // 【新增】从消费者数组中注销自己
    if (consumer_id_ != UINT32_MAX && shm_ctrl) {
        ConsumerState& my_state = shm_ctrl->consumers[consumer_id_];
        my_state.valid_flag = 0;  // 标记为无效
        __sync_sub_and_fetch(&shm_ctrl->num_consumers, 1);
        LOG_INFO("Consumer %u unregistered", consumer_id_);
        consumer_id_ = UINT32_MAX;
    }

    unimport_gpu_handles();
    detach_shm();

    connected_ = false;
    LOG_INFO("Consumer disconnected");
}

// 【新增】更新心跳（告诉生产者该消费者还活着）
void StitchIPCConsumer::update_heartbeat() {
    if (!connected_ || consumer_id_ == UINT32_MAX || !shm_ctrl) {
        return;
    }

    ConsumerState& my_state = shm_ctrl->consumers[consumer_id_];
    my_state.last_heartbeat_ns = get_timestamp_ns();
}

void StitchIPCConsumer::get_config(uint32_t& width, uint32_t& height,
                                    PixelFormat& format) const {
    if (!connected_) {
        LOG_ERROR("Not connected");
        return;
    }
    width = shm_ctrl->header.frame_width;
    height = shm_ctrl->header.frame_height;
    format = shm_ctrl->header.pixel_format;
}

bool StitchIPCConsumer::is_producer_alive(int heartbeat_timeout_ms) const {
    if (!connected_) return false;

    uint64_t now_ns = get_timestamp_ns();
    uint64_t heartbeat_ns = shm_ctrl->header.producer_heartbeat_ns;
    uint64_t elapsed_ns = now_ns - heartbeat_ns;
    uint64_t timeout_ns = (uint64_t)heartbeat_timeout_ms * 1000000;

    return elapsed_ns < timeout_ns;
}
