/**
 * Pipeline Configuration - Extended for IPC Support
 * 
 * Add these fields to your existing pipeline config parsing:
 * - enable_ipc_export (bool): Enable IPC frame export to AI process
 * - ipc_ring_size (int): Number of ring buffer slots (default 4, max 8)
 * - ipc_gpu_id (int): GPU ID for IPC producer (default 0)
 */

// In Pipeline.cpp or your config loader:

#include "nlohmann/json.hpp"
#include "AIConsumer.h"

using json = nlohmann::json;

/**
 * Example: Load IPC config from JSON
 */
void Pipeline::initIPCExport(const json& config, CreationObjects& objects) {
    
    // Check if IPC export is enabled
    bool enable_ipc = false;
    try {
        enable_ipc = config.value("enable_ipc_export", false);
    } catch (...) {
        enable_ipc = false;
    }
    
    if (!enable_ipc) {
        LOG_INFO("Pipeline: IPC export disabled");
        return;
    }
    
    // Parse IPC config
    AIConsumer::Config ipc_cfg;
    ipc_cfg.pipeline_id = m_create_obj.pipeline_id;
    
    try {
        ipc_cfg.gpu_id = config.value("ipc_gpu_id", 0);
        ipc_cfg.ring_size = config.value("ipc_ring_size", 4);
        ipc_cfg.enable_ipc = true;
    } catch (const std::exception& e) {
        LOG_WARN("Pipeline: Failed to parse IPC config: %s", e.what());
        return;
    }
    
    LOG_INFO("Pipeline: Creating AIConsumer with config "
             "(pipeline=%u, gpu=%u, ring=%u)",
             ipc_cfg.pipeline_id, ipc_cfg.gpu_id, ipc_cfg.ring_size);
    
    // Create AI consumer
    AIConsumer* ai_consumer = new AIConsumer(ipc_cfg);
    
    // Get stitch consumer output resolution
    Consumer* stitch_consumer = getStitchConsumer(objects);
    if (!stitch_consumer) {
        LOG_ERROR("Pipeline: Stitch consumer not found");
        delete ai_consumer;
        return;
    }
    
    // Get output dimensions
    // (You may need to extract these from your stitch consumer or config)
    uint32_t output_width = m_create_obj.output_width;   // or read from config
    uint32_t output_height = m_create_obj.default_height; // or read from config
    
    // Initialize AI consumer with stitch output dimensions
    if (ai_consumer->init(output_width, output_height) < 0) {
        LOG_ERROR("Pipeline: Failed to init AIConsumer");
        delete ai_consumer;
        return;
    }
    
    // Subscribe to stitch consumer's output
    ai_consumer->setChannel(stitch_consumer->getChannel2Show());
    
    // Add to consumer tasks
    m_consumerTask.push_back(ai_consumer);
    
    LOG_INFO("Pipeline: AIConsumer added to pipeline (will export frames via IPC)");
}

/**
 * Example: Call from Pipeline constructor
 * 
 * In your Pipeline::Pipeline() constructor, after creating stitch consumer,
 * add this call:
 * 
 *   // ... existing init code ...
 *   Consumer* stitch = createStitchConsumer(objects);
 *   m_consumerTask.push_back(stitch);
 *   
 *   // NEW: Initialize IPC export if configured
 *   this->initIPCExport(config_json, objects);
 *   
 *   // ... rest of init ...
 */

/**
 * Example JSON config with IPC enabled:
 * 
 * {
 *   "global": { ... },
 *   "pipeline": [
 *     {
 *       "name": "group0",
 *       "pipeline_id": 0,
 *       "enable": true,
 *       ...
 *       "enable_ipc_export": true,          // Enable IPC
 *       "ipc_ring_size": 4,                 // 4-slot ring (can be 2, 4, 8)
 *       "ipc_gpu_id": 0                     // Use GPU 0
 *     }
 *   ]
 * }
 */
