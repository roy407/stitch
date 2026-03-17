# IPC 模块测试和验证指南

## 单元测试

### 1. 基础内存结构测试

**目标**：验证共享内存结构大小和对齐

```cpp
// test/test_structures.cpp
#include "stitch_ipc_common.h"
#include <cassert>
#include <cstdio>

void test_structure_sizes() {
    printf("=== Structure Size Tests ===\n");
    
    // 验证大小（应该与设计一致）
    printf("ControlBlockHeader: %zu bytes\n", sizeof(ControlBlockHeader));
    assert(sizeof(ControlBlockHeader) == 64);
    
    printf("SlotMetadata: %zu bytes\n", sizeof(SlotMetadata));
    assert(sizeof(SlotMetadata) == 256);
    
    printf("SharedMemControlBlock: %zu bytes\n", sizeof(SharedMemControlBlock));
    // Should be header + slots (64 + 8*256 = 2112 bytes)
    assert(sizeof(SharedMemControlBlock) == 64 + 8*256);
    
    printf("✓ All structure sizes correct\n");
}

void test_alignment() {
    printf("=== Structure Alignment Tests ===\n");
    
    SharedMemControlBlock* block = nullptr;
    
    // Verify field offsets (important for IPC)
    printf("ControlBlockHeader offset: 0\n");
    assert(offsetof(SharedMemControlBlock, header) == 0);
    
    printf("Slots offset: %zu\n", offsetof(SharedMemControlBlock, slots));
    assert(offsetof(SharedMemControlBlock, slots) == sizeof(ControlBlockHeader));
    
    printf("✓ All alignments correct\n");
}

int main() {
    test_structure_sizes();
    test_alignment();
    printf("\n✓ All structure tests passed\n");
    return 0;
}
```

**编译和运行**：

```bash
cd /home/ling/stitch/build
g++ -I../components/shm/include ../components/shm/example/test_structures.cpp -o test_structures
./test_structures
```

### 2. 针对 SHM 的单进程测试

**目标**：在单个进程中测试创建/写入/读取 shm

```cpp
// test/test_shm_single_process.cpp
#include "stitch_ipc_common.h"
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <cstring>
#include <cstdio>

int test_shm_create_and_map() {
    printf("=== Single Process SHM Test ===\n");
    
    const char* shm_name = "/test_ipc_shm";
    int shm_fd;
    
    // Clean up old shm first
    shm_unlink(shm_name);
    
    // Create SHM
    shm_fd = shm_open(shm_name, 
                      O_CREAT | O_RDWR | O_EXCL,
                      0666);
    if (shm_fd < 0) {
        perror("shm_open create");
        return -1;
    }
    
    printf("✓ Created SHM: %s\n", shm_name);
    
    // Set size
    size_t block_size = sizeof(SharedMemControlBlock);
    if (ftruncate(shm_fd, block_size) < 0) {
        perror("ftruncate");
        close(shm_fd);
        shm_unlink(shm_name);
        return -1;
    }
    
    printf("✓ Set SHM size: %zu bytes\n", block_size);
    
    // Map
    SharedMemControlBlock* block = 
        (SharedMemControlBlock*)mmap(nullptr, block_size,
                                     PROT_READ | PROT_WRITE,
                                     MAP_SHARED, shm_fd, 0);
    
    if (block == MAP_FAILED) {
        perror("mmap");
        close(shm_fd);
        shm_unlink(shm_name);
        return -1;
    }
    
    printf("✓ Mapped SHM: %p\n", block);
    
    // Write test data
    block->header.magic = MAGIC_VALUE;
    block->header.version = PROTOCOL_VERSION;
    block->header.producer_pid = getpid();
    
    printf("✓ Wrote header: magic=0x%x, version=%u, pid=%u\n",
           block->header.magic, block->header.version, block->header.producer_pid);
    
    // Verify read
    if (block->header.magic != MAGIC_VALUE) {
        printf("✗ Magic mismatch: 0x%x != 0x%x\n", 
               block->header.magic, MAGIC_VALUE);
        return -1;
    }
    
    printf("✓ Read back verified\n");
    
    // Cleanup
    munmap(block, block_size);
    close(shm_fd);
    shm_unlink(shm_name);
    
    printf("✓ SHM test passed\n\n");
    return 0;
}

int main() {
    return test_shm_create_and_map();
}
```

## 集成测试

### 3. 简单生产者-消费者测试

**目标**：两个进程，互相传输一帧

```bash
#!/bin/bash
# test/run_producer_consumer_test.sh

set -e

BUILD_DIR="/home/ling/stitch/build"
COMPONENTS_DIR="/home/ling/stitch/components"

echo "=== Building IPC Library ==="
cd "$BUILD_DIR"
make stitch_ipc -j$(nproc)

echo "=== Cleaning old SHM ==="
rm -f /dev/shm/stitch_ipc_*

echo "=== Starting Producer ==="
${COMPONENTS_DIR}/shm/example/producer_example > /tmp/producer.log 2>&1 &
PROD_PID=$!
echo "Producer PID: $PROD_PID"

echo "=== Waiting for producer to initialize ==="
sleep 1

echo "=== Starting Consumer ==="
${COMPONENTS_DIR}/shm/example/consumer_example > /tmp/consumer.log 2>&1 &
CONS_PID=$!
echo "Consumer PID: $CONS_PID"

echo "=== Letting them run for 5 seconds ==="
sleep 5

echo "=== Stopping processes ==="
kill $PROD_PID || true
kill $CONS_PID || true

# Check logs for errors
echo ""
echo "=== Producer Output ==="
cat /tmp/producer.log | head -30

echo ""
echo "=== Consumer Output ==="
cat /tmp/consumer.log | head -30

# Verify test passed
if grep -q "ERROR" /tmp/producer.log; then
    echo "✗ Producer reported errors"
    exit 1
fi

if grep -q "ERROR" /tmp/consumer.log; then
    echo "✗ Consumer reported errors"
    exit 1
fi

echo ""
echo "✓ Producer-Consumer test passed"
```

## 性能测试

### 4. 延迟测试

```cpp
// test/test_latency.cpp
#include "stitch_ipc_common.h"
#include <chrono>
#include <cstdio>
#include <vector>
#include <algorithm>

class LatencyMeasurer {
public:
    void record(double latency_ms) {
        latencies_.push_back(latency_ms);
    }
    
    void print_stats() {
        if (latencies_.empty()) return;
        
        std::sort(latencies_.begin(), latencies_.end());
        
        double sum = 0;
        for (auto l : latencies_) sum += l;
        double avg = sum / latencies_.size();
        
        double p50 = latencies_[latencies_.size() * 0.50];
        double p95 = latencies_[latencies_.size() * 0.95];
        double p99 = latencies_[latencies_.size() * 0.99];
        double min_val = latencies_.front();
        double max_val = latencies_.back();
        
        printf("Latency Statistics (n=%zu):\n", latencies_.size());
        printf("  Min:  %.3f ms\n", min_val);
        printf("  Avg:  %.3f ms\n", avg);
        printf("  P50:  %.3f ms\n", p50);
        printf("  P95:  %.3f ms\n", p95);
        printf("  P99:  %.3f ms\n", p99);
        printf("  Max:  %.3f ms\n", max_val);
    }

private:
    std::vector<double> latencies_;
};

// Example: Measure GPUmemcpy latency for stitched frame size
void measure_gpu_memcpy_latency() {
    cudaSetDevice(0);
    
    // Group0 frame: 1920x960 NV12 @ 1.5 bytes per pixel
    const int WIDTH = 1920;
    const int HEIGHT = 960;
    const size_t FRAME_SIZE = WIDTH * HEIGHT * 3 / 2;
    
    uint8_t* gpu_ptr;
    cudaMalloc(&gpu_ptr, FRAME_SIZE);
    
    LatencyMeasurer measurer;
    const int ITERATIONS = 1000;
    
    printf("Measuring GPU memcpy latency (%zu bytes, %d iterations)...\n", 
           FRAME_SIZE, ITERATIONS);
    
    for (int i = 0; i < ITERATIONS; i++) {
        auto t_start = std::chrono::high_resolution_clock::now();
        
        // Simulate async copy (don't actually allocate host mem)
        cudaMemcpyAsync(gpu_ptr, gpu_ptr, FRAME_SIZE, 
                       cudaMemcpyDeviceToDevice, 0);
        cudaStreamSynchronize(0);
        
        auto t_end = std::chrono::high_resolution_clock::now();
        double latency_ms = 
            std::chrono::duration<double, std::milli>(t_end - t_start).count();
        
        measurer.record(latency_ms);
    }
    
    measurer.print_stats();
    
    cudaFree(gpu_ptr);
}
```

## 验证清单

### 运行环境检查

```bash
#!/bin/bash
# check_ipc_prerequisites.sh

echo "=== IPC Environment Check ==="

# Check POSIX shm support
echo -n "POSIX SHM: "
if [ -d /dev/shm ]; then
    echo "✓"
else
    echo "✗ (missing /dev/shm)"
    exit 1
fi

# Check CUDA
echo -n "CUDA: "
if command -v nvidia-smi &> /dev/null; then
    echo "✓"
    nvidia-smi --query-gpu=compute_cap --format=csv,noheader
else
    echo "✗ (nvidia-smi not found)"
    exit 1
fi

# Check C++ compiler
echo -n "C++17 Compiler: "
if g++ --version | grep -q "9\|10\|11\|12"; then
    echo "✓"
else
    echo "⚠ (recommend g++ 9+)"
fi

# Check shared memory space
echo -n "SHM available: "
AVAIL=$(df /dev/shm | tail -1 | awk '{print $4}')
echo "$AVAIL KB"

echo ""
echo "✓ Environment check passed"
```

## 调试技巧

### 查看 SHM 内容

```bash
# List all IPC shared memories
ls -la /dev/shm/stitch_ipc_*

# Get SHM size
stat /dev/shm/stitch_ipc_ctrl_0

# Use gdb to inspect
gdb -p $(pidof main)
# (gdb) call (void)dump_ipc_state()

# Or create a simple inspector
cat > /tmp/inspect_shm.py << 'EOF'
#!/usr/bin/env python3
import os
import struct

shm_path = "/dev/shm/stitch_ipc_ctrl_0"
if not os.path.exists(shm_path):
    print(f"SHM not found: {shm_path}")
    exit(1)

with open(shm_path, 'rb') as f:
    # Read header
    magic, ver, pid = struct.unpack('<IHI', f.read(10))
    print(f"Magic: 0x{magic:08x}")
    print(f"Version: {ver}")
    print(f"Producer PID: {pid}")
    
print("✓ SHM is readable")
EOF
python3 /tmp/inspect_shm.py
```

---

**质量指标**：
- [ ] 所有单元测试通过
- [ ] 生产者-消费者集成测试通过
- [ ] 延迟 < 1ms（单帧发布）  
- [ ] GPU 显存占用在预期范围
- [ ] 无内存泄漏（valgrind clean）
