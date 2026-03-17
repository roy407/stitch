#include "AIConsumer.h"
#include "log.hpp"
#include <chrono>
#include <numeric>

AIConsumer::AIConsumer(const Config& cfg)
    : config_(cfg),
      ipc_producer_(nullptr),
      frame_id_(0) {
    m_type = ConsumerType::AI;
    m_name = "AIConsumer_p" + std::to_string(cfg.pipeline_id);
}

AIConsumer::~AIConsumer() {
    if (ipc_producer_) {
        LOG_INFO("AIConsumer: Cleanup IPC producer");
        ipc_producer_->cleanup();
    }
}

int AIConsumer::init(uint32_t width, uint32_t height) {
    if (!config_.enable_ipc) {
        LOG_INFO("AIConsumer: IPC disabled in config");
        return 0;
    }
    
    LOG_INFO("AIConsumer::init() - w=%u h=%u gpu_id=%u ring_size=%u",
             width, height, config_.gpu_id, config_.ring_size);
    
    ipc_producer_ = std::make_unique<StitchIPCProducer>();
    
    int ret = ipc_producer_->init(
        config_.pipeline_id,
        config_.gpu_id,
        width,
        height,
        PixelFormat::YUV420,
        config_.ring_size
    );
    
    if (ret < 0) {
        LOG_ERROR("AIConsumer: Failed to init IPC producer, ret=%d", ret);
        ipc_producer_ = nullptr;
        return ret;
    }
    
    LOG_INFO("AIConsumer: IPC producer initialized successfully");
    return 0;
}

void AIConsumer::run() {
    LOG_INFO("AIConsumer::run() starting (pipeline=%u, thread_id=%u)",
             config_.pipeline_id, std::this_thread::get_id());
    
    if (!m_channel) {
        LOG_ERROR("AIConsumer: No channel to subscribe");
        return;
    }
    
    Frame frame;
    std::chrono::high_resolution_clock::time_point t_start;
    uint32_t cleanup_counter = 0;  // 用于定期清理死消费者
    
    while (running) {
        // Receive frame from stitch consumer
        if (!m_channel->recv(frame, 100)) {
            // Timeout or channel closed
            if (!running) break;
            continue;
        }
        
        stats_.frames_received++;
        
        // Guard: Check IPC producer is ready
        if (!ipc_producer_ || !isProducerReady()) {
            LOG_DEBUG("AIConsumer: Producer not ready, dropping frame %llu", frame_id_);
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
                    
                    LOG_DEBUG("AIConsumer: Published frame %llu (%.2f ms)", 
                              frame_id_, publish_time_ms);
                } else {
                    stats_.frames_dropped++;
                    LOG_WARN("AIConsumer: Failed to publish frame %llu, ret=%d",
                             frame_id_, pub_ret);
                }
                
                frame_id_++;
                
            } catch (const std::exception& e) {
                LOG_ERROR("AIConsumer: Exception during publish: %s", e.what());
                stats_.frames_dropped++;
            }
        } else {
            LOG_WARN("AIConsumer: Frame has no GPU data");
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
            LOG_INFO("AIConsumer stats - received=%llu, published=%llu, dropped=%llu, "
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

FrameChannel* AIConsumer::getChannel2Subscribe() {
    return &subscribe_channel_;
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
    if (!ipc_producer_) return false;
    
    // Check if producer process is alive (within 2 second timeout)
    return ipc_producer_->is_producer_alive(2000);
}
