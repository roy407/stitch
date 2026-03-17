#!/bin/bash
#
# Verify IPC Module Installation
# 检查所有 IPC 模块文件是否齐全
#

set -e

STITCH_ROOT="/home/ling/stitch"
SHM_DIR="${STITCH_ROOT}/components/shm"
CAMERA_MANAGER_DIR="${STITCH_ROOT}/camera_manager"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'  # No Color

TOTAL_FILES=0
FOUND_FILES=0
ERRORS=0

check_file() {
    local file_path=$1
    local file_desc=$2
    
    TOTAL_FILES=$((TOTAL_FILES + 1))
    
    if [ -f "$file_path" ]; then
        local size=$(stat -f%z "$file_path" 2>/dev/null || stat -c%s "$file_path" 2>/dev/null || echo "?")
        echo -e "${GREEN}✓${NC} $file_desc ($size bytes)"
        echo "  $file_path"
        FOUND_FILES=$((FOUND_FILES + 1))
    else
        echo -e "${RED}✗${NC} $file_desc"
        echo "  $file_path"
        ERRORS=$((ERRORS + 1))
    fi
}

check_dir() {
    local dir_path=$1
    local dir_desc=$2
    
    if [ -d "$dir_path" ]; then
        echo -e "${GREEN}✓${NC} $dir_desc exists"
        echo "  $dir_path"
    else
        echo -e "${RED}✗${NC} $dir_desc missing"
        echo "  $dir_path"
        ERRORS=$((ERRORS + 1))
    fi
}

echo "=========================================="
echo "IPC Module Installation Verification"
echo "=========================================="
echo ""

echo "📁 Directory Structure"
echo "---"
check_dir "$SHM_DIR" "components/shm"
check_dir "$SHM_DIR/include" "components/shm/include"
check_dir "$SHM_DIR/src" "components/shm/src"
check_dir "$SHM_DIR/example" "components/shm/example"
check_dir "$CAMERA_MANAGER_DIR/include" "camera_manager/include"
check_dir "$CAMERA_MANAGER_DIR/src" "camera_manager/src"
echo ""

echo "📄 Core Library Files (components/shm/)"
echo "---"
check_file "$SHM_DIR/include/stitch_ipc_common.h" "stitch_ipc_common.h"
check_file "$SHM_DIR/include/stitch_ipc_producer.h" "stitch_ipc_producer.h"
check_file "$SHM_DIR/include/stitch_ipc_consumer.h" "stitch_ipc_consumer.h"
check_file "$SHM_DIR/src/stitch_ipc_producer.cpp" "stitch_ipc_producer.cpp"
check_file "$SHM_DIR/src/stitch_ipc_consumer.cpp" "stitch_ipc_consumer.cpp"
check_file "$SHM_DIR/CMakeLists.txt" "CMakeLists.txt"
echo ""

echo "📚 Documentation"
echo "---"
check_file "$SHM_DIR/README.md" "README.md"
check_file "$SHM_DIR/QUICK_START.md" "QUICK_START.md"
check_file "$SHM_DIR/INTEGRATION_GUIDE.md" "INTEGRATION_GUIDE.md"
check_file "$SHM_DIR/TESTING_GUIDE.md" "TESTING_GUIDE.md"
check_file "$SHM_DIR/DELIVERY_CHECKLIST.md" "DELIVERY_CHECKLIST.md"
echo ""

echo "📝 Example Files"
echo "---"
check_file "$SHM_DIR/example/producer_example.cpp" "producer_example.cpp"
check_file "$SHM_DIR/example/consumer_example.cpp" "consumer_example.cpp"
check_file "$SHM_DIR/example/pipeline_integration_config.cpp" "pipeline_integration_config.cpp"
echo ""

echo "🔧 Pipeline Integration Files"
echo "---"
check_file "$CAMERA_MANAGER_DIR/include/AIConsumer.h" "AIConsumer.h"
check_file "$CAMERA_MANAGER_DIR/src/AIConsumer.cpp" "AIConsumer.cpp"
echo ""

echo "=========================================="
echo "Summary"
echo "=========================================="
echo "Files Found: $FOUND_FILES / $TOTAL_FILES"

if [ $ERRORS -eq 0 ]; then
    echo -e "${GREEN}✓ All files present and accounted for!${NC}"
    echo ""
    echo "Next steps:"
    echo "1. Compile: cd /home/ling/stitch/build && cmake .. && make -j\$(nproc) stitch_ipc"
    echo "2. Integrate: Modify camera_manager/src/Pipeline.cpp (see QUICK_START.md)"
    echo "3. Test: Start processes and verify frame transfer"
    exit 0
else
    echo -e "${RED}✗ Missing $ERRORS file(s)${NC}"
    echo ""
    echo "Please ensure all files are copied to the correct locations."
    echo "See DELIVERY_CHECKLIST.md for file locations."
    exit 1
fi
