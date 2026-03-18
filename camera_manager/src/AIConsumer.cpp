#include "AIConsumer.h"
#include "log.hpp"
#include <chrono>
#include <numeric>
#include <thread>

AIConsumer::AIConsumer(const Config& cfg)
    : config_(cfg), ipc_producer_(nullptr), frame_id_(0) {
}

AIConsumer::~AIConsumer() {
}

int AIConsumer::init(uint32_t width, uint32_t height) {
    frame_width_ = width;
    frame_height_ = height;
    
    if (!config_.enable_ipc) {
        LOG_INFO("AIConsumer: IPC disabled");
        return 0;
    }
    
    LOG_INFO("AIConsumer: Initializing (pipeline=%u, %ux%u, gpu=%u)",
             config_.pipeline_id, width, height, config_.gpu_id);
    
    //创建 GPU IPC producer
    ipc_producer_ = std::make_shared<StitchIPCProducer>();
    
    // 初始化(简单配置)
    if (ipc_producer_->init(
        config_.pipeline_id,
        config_.gpu_id,
        width,
        height,
        PixelFormat::YUV420,
        config_.ring_size) < 0) {
        LOG_ERROR("AIConsumer: Failed to initialize GPU IPC producer");
        ipc_producer_ = nullptr;
        return -1;
    }
    
    LOG_INFO("AIConsumer: GPU IPC producer initialized");
    initialized_ = true;
    return 0;
}

void AIConsumer::setChannel(FrameChannel* channel) {
    m_channelFromStitch = channel;
}

void AIConsumer::run() {
    LOG_INFO("AIConsumer::run() starting (pipeline=%u)",
             config_.pipeline_id);
    
    if (!m_channelFromStitch) {
        LOG_ERROR("AIConsumer: No channel to subscribe");
        return;
    }
    
    Frame frame;
    std::chrono::high_resolution_clock::time_point t_start;
    uint32_t cleanup_counter = 0;  // 用于定期清理死消费者
    
    while (running_) {
        // Receive frame from stitch consumer
        if (!m_channelFromStitch->recv(frame)) {
            // Timeout or channel closed
            if (!running) break;
            continue;
        }
        
        stats_.frames_received++;
        
        // Guard: Check IPC producer is ready
        if (!ipc_producer_) {
            LOG_DEBUG("AIConsumer: Producer not ready, dropping frame " PRIu64, frame_id_);
            stats_.frames_dropped++;
            if (frame.m_data) av_frame_free(&frame.m_data);
            continue;
        }
        
        // 【新增】定期更新最慢消费者进度和清理死消费者
        if ((cleanup_counter++ % 200) == 0) {
            ipc_producer_->update_min_consumer_seq();
            uint32_t cleaned = ipc_producer_->cleanup_dead_consumers();
            if (cleaned > 0) {
                LOG_INFO("AIConsumer: Cleaned up %u dead consumers", cleaned);
            }
            
            uint32_t active = ipc_producer_->get_active_consumer_count();
            LOG_DEBUG("AIConsumer: Active consumers: %u", active);
        }
        
        // Publish to AI process
        if (frame.m_data && frame.m_data->data[0] && frame.m_data->data[1]) {
            t_start = std::chrono::high_resolution_clock::now();
            
            uint8_t* gpu_y = frame.m_data->data[0];
            uint8_t* gpu_uv = frame.m_data->data[1];
            uint32_t stride_y = frame.m_data->linesize[0];
            uint32_t stride_uv = frame.m_data->linesize[1];
            uint64_t timestamp_ns = frame.m_timestamp;

            // 【新增】诊断日志（前 10 帧输出详细信息）
            if (frame_id_ < 10) {
                LOG_INFO("AIConsumer: Frame %" PRIu64 " - Resolution: %ux%u | "
                         "Y_ptr=%p, UV_ptr=%p | stride_y=%u, stride_uv=%u",
                         frame_id_, frame_width_, frame_height_, 
                         (void*)gpu_y, (void*)gpu_uv, stride_y, stride_uv);
            }
            
            try {
                int pub_ret = ipc_producer_->publish_frame(
                    gpu_y, gpu_uv,
                    stride_y, stride_uv,
                    frame_id_,
                    timestamp_ns
                );
                
                auto t_end = std::chrono::high_resolution_clock::now();
                double publish_time_ms = 
                    std::chrono::duration<double, std::milli>(t_end - t_start).count();
                
                if (pub_ret >= 0) {
                    stats_.frames_published++;
                    
                    // Track timing
                    if (publish_times_.size() >= MAX_TIMING_SAMPLES) {
                        publish_times_.erase(publish_times_.begin());
                    }
                    publish_times_.push_back(publish_time_ms);
                    
                    LOG_DEBUG("AIConsumer: Published frame %" PRIu64 " (%.2f ms)", 
                              frame_id_, publish_time_ms);
                } else {
                    stats_.frames_dropped++;
                    // 【改进】更详细的错误诊断
                    LOG_WARN("AIConsumer: Failed to publish frame %" PRIu64 " (ret=%d) | "
                             "Resolution: %ux%u | Data: Y=%p, UV=%p | Stride: Y=%u, UV=%u",
                             frame_id_, pub_ret, frame_width_, frame_height_,
                             (void*)gpu_y, (void*)gpu_uv, stride_y, stride_uv);
                }
                
                frame_id_++;
                
            } catch (const std::exception& e) {
                LOG_ERROR("AIConsumer: Exception during publish: %s", e.what());
                stats_.frames_dropped++;
            }
        } else {
            // 【改进】详细指出缺少哪个数据
            if (!frame.m_data) {
                LOG_WARN("AIConsumer: Frame m_data is nullptr");
            } else {
                LOG_WARN("AIConsumer: Frame has incomplete GPU data - Y:%p, UV:%p",
                         (void*)frame.m_data->data[0], (void*)frame.m_data->data[1]);
            }
            stats_.frames_dropped++;
        }
        
        // Cleanup frame
        if (frame.m_data) {
            av_frame_free(&frame.m_data);
        }
        
        // Periodic logging
        if ((stats_.frames_received % 200) == 0) {
            updateStats();
            uint32_t active = ipc_producer_->get_active_consumer_count();
            LOG_INFO("AIConsumer stats - received=" PRIu64 ", published=" PRIu64 ", dropped=" PRIu64 ", "
                     "avg_pub=%.2f ms, active_consumers=%u",
                     stats_.frames_received,
                     stats_.frames_published,
                     stats_.frames_dropped,
                     stats_.avg_publish_time_ms,
                     active);
        }
    }
    
    LOG_INFO("AIConsumer::run() exiting");
}

AIConsumer::Stats AIConsumer::getStats() const {
    return stats_;
}

void AIConsumer::updateStats() {
    if (!publish_times_.empty()) {
        stats_.avg_publish_time_ms = 
            std::accumulate(publish_times_.begin(), publish_times_.end(), 0.0) 
            / publish_times_.size();
    }
}

bool AIConsumer::isProducerReady() const {
    return ipc_producer_ != nullptr;
}
