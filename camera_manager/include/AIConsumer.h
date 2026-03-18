#pragma once
#include "Consumer.h"
#include "Channel.h"
#include "stitch_ipc_producer.h"
#include <memory>

extern "C" {
    #include "libavformat/avformat.h"  
    #include "libavutil/pixfmt.h"
}

/**
 * AIConsumer - Bridges stitched frames to AI process via GPU IPC
 * 
 * This consumer subscribes to StitchConsumer's output (FrameChannel with AVFrames)
 * and forwards frames to an independent AI process via GPU IPC.
 */
class AIConsumer : public Consumer {
public:
    struct Config {
        uint32_t pipeline_id = 0;
        uint32_t gpu_id = 0;
        uint32_t ring_size = 4;
        bool enable_ipc = true;
    };

public:
    explicit AIConsumer(const Config& cfg);
    ~AIConsumer() override;
    
    /**
     * Initialize GPU IPC producer with frame dimensions
     */
    int init(uint32_t width, uint32_t height);
    
    /**
     * Subscribe to stitch output channel
     */
    void setChannel(FrameChannel* channel);
    
    /**
     * Main consumer loop
     */
    void run() override;
    
    /**
     * Get statistics
     */
    struct Stats {
        uint64_t frames_received = 0;
        uint64_t frames_published = 0;
        uint64_t frames_dropped = 0;
        double avg_publish_time_ms = 0.0;
    };
    
    Stats getStats() const;

private:
    void updateStats();
    bool isProducerReady() const;
    
    Config config_;
    std::shared_ptr<StitchIPCProducer> ipc_producer_;
    FrameChannel* m_channelFromStitch = nullptr;
    
    Stats stats_;
    uint64_t frame_id_ = 0;
    uint32_t frame_width_ = 0;
    uint32_t frame_height_ = 0;
    bool initialized_ = false;
    bool running_ = true;  // Control thread lifecycle
    
    std::vector<double> publish_times_;
    static const size_t MAX_TIMING_SAMPLES = 100;
};
