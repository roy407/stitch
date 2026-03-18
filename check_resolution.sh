#!/bin/bash
# 查看完整诊断日志 - 查看实际分辨率

cd /home/ling/stitch
echo "检查诊断日志中的分辨率信息..."
echo ""
bash run_diagnostic.sh 2>&1 > /tmp/full_diagnostic.log
cat /tmp/full_diagnostic.log | grep -E "Resolution|stride|size" | head -20
