#ifndef VISION_ENGINE_AI_CONSUMER_H
#define VISION_ENGINE_AI_CONSUMER_H

#include "Consumer.h"
#include "stitch_ipc_producer.h"
#include <memory>

/**
 * AIConsumer - Bridges stitched frames to AI process via IPC
 * 
 * This consumer subscribes to the stitched output and forwards frames
 * to an independent AI process (target detection/tracking) via GPU IPC.
 * 
 * Data Flow:
 *   StitchConsumer (GPU) -> AIConsumer -> GPU IPC shm/mem handles -> AIProcess
 */
class AIConsumer : public Consumer {
public:
    struct Config {
        uint32_t pipeline_id;
        uint32_t gpu_id;
        uint32_t ring_size;        // Number of ring buffer slots (default: 4)
        bool enable_ipc;           // Whether to actually publish frames
        
        Config() : pipeline_id(0), gpu_id(0), ring_size(4), enable_ipc(true) {}
    };

public:
    explicit AIConsumer(const Config& cfg);
    
    ~AIConsumer() override;
    
    /**
     * Initialize before subscribing to channels
     * Should be called with actual frame dimensions from stitch consumer
     */
    int init(uint32_t width, uint32_t height);
    
    /**
     * Main consumer loop - receives frames and publishes to AI process
     */
    void run() override;
    
    /**
     * Get the subscribing channel (points to stitch output)
     */
    FrameChannel* getChannel2Subscribe() override;
    
    /**
     * Returns channel for downstream consumers (nullptr - terminal consumer)
     */
    FrameChannel* getChannel2Show() override { return nullptr; }
    
    /**
     * Get current statistics
     */
    struct Stats {
        uint64_t frames_received = 0;
        uint64_t frames_published = 0;
        uint64_t frames_dropped = 0;
        double avg_publish_time_ms = 0.0;
    };
    
    Stats getStats() const;
    
    /**
     * Check if IPC producer is running
     */
    bool isProducerReady() const;

private:
    void updateStats();
    
    Config config_;
    std::unique_ptr<StitchIPCProducer> ipc_producer_;
    FrameChannel subscribe_channel_;
    
    Stats stats_;
    uint64_t frame_id_;
    
    // For timing statistics
    std::vector<double> publish_times_;
    static const size_t MAX_TIMING_SAMPLES = 100;
};

#endif  // VISION_ENGINE_AI_CONSUMER_H
