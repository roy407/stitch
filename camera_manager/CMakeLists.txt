add_library(camera_manager STATIC
  src/camera_manager.cpp
  src/TaskManager.cpp
  src/Producer.cpp
  src/Consumer.cpp
  src/PacketProducer.cpp
  src/RTSPPacketProducer.cpp
  src/MP4PacketProducer.cpp
  src/USBPacketProducer.cpp
  src/SingleViewConsumer.cpp
  src/RtspConsumer.cpp
  src/StitchConsumer.cpp
  src/LogConsumer.cpp
  src/cuda_handle_init.cpp
  src/JetsonDecoderConsumer.cpp
  src/DecoderConsumer.cpp
  src/EncoderConsumer.cpp
  src/CallbackConsumer.cpp
  src/AIConsumer.cpp
  src/Pipeline.cpp
)

target_include_directories(camera_manager PRIVATE 
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../core/utils/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../core/rtsp/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../core/operator/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../core/operator/include/nvidia
    ${CMAKE_CURRENT_SOURCE_DIR}/../core/config/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../components/shm/include
    ${FFMPEG_INCLUDE_DIRS}
    ${TOP_DIR}/inc
)

# 链接库文件
target_link_libraries(camera_manager PRIVATE 
  avcodec
  avformat
  avutil
  avdevice
  swscale
  pthread
  config
  cuda 
  operator_nvidia
  utils
  stitch_ipc
)