#include "../../../config/include/config.h"
#include <cuda_runtime.h>
#include <stdint.h>
#include <iostream>
using namespace std;

__global__ void stitch_kernel_Y_with_mapping_table_yuv420p(
    uint8_t** inputs_y, int* input_linesize_y,
    uint8_t* output_y, int output_linesize_y,
    int cam_num, int single_width, int width, int height,
    const void* mapping_table_ptr)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    
    const MapWeightEntry* map_table = (const MapWeightEntry*)mapping_table_ptr;
    // VERY IMPORTANT: Python script exports taking transpose (column-major)
    // So the array is stored as map_table[x * height + y]
    MapWeightEntry entry = map_table[x * height + y];
    
    uint16_t cam1 = entry.cam1;
    uint16_t map_x1 = entry.x1;
    uint16_t map_y1 = entry.y1;
    float w1 = entry.w1;

    if (cam1 >= cam_num || map_x1 >= single_width || map_y1 >= height || w1 == 0.0f) {
        output_y[y * output_linesize_y + x] = 0;
        return;
    }

    uint8_t* input_y1 = inputs_y[cam1];
    int in_pitch_y1 = input_linesize_y[cam1];
    float val_y = input_y1[map_y1 * in_pitch_y1 + map_x1] * w1;

    uint16_t cam2 = entry.cam2;
    if (entry.w2 > 0.0f && cam2 < cam_num) {
        uint16_t map_x2 = entry.x2;
        uint16_t map_y2 = entry.y2;
        if (map_x2 < single_width && map_y2 < height) {
            uint8_t* input_y2 = inputs_y[cam2];
            int in_pitch_y2 = input_linesize_y[cam2];
            val_y += input_y2[map_y2 * in_pitch_y2 + map_x2] * entry.w2;
        }
    }

    output_y[y * output_linesize_y + x] = (uint8_t)min(255.0f, max(0.0f, val_y));
}

__global__ void stitch_kernel_UV_with_mapping_table_yuv420p(
    uint8_t** inputs_u, int* input_linesize_u, uint8_t** inputs_v, int* input_linesize_v,
    uint8_t* output_uv, int output_linesize_uv,
    int cam_num, int single_width, int width, int height, 
    const void* mapping_table_ptr)
{
    int x = (blockIdx.x * blockDim.x + threadIdx.x) << 1;
    int y = (blockIdx.y * blockDim.y + threadIdx.y) << 1;

    if (x >= width || y >= height)
        return;

    const MapWeightEntry* map_table = (const MapWeightEntry*)mapping_table_ptr;
    // Same col-major fetching
    MapWeightEntry entry = map_table[x * height + y];

    uint16_t cam1 = entry.cam1;
    uint16_t map_x1 = entry.x1;
    uint16_t map_y1 = entry.y1;
    float w1 = entry.w1;

    if (cam1 >= cam_num || map_x1 >= single_width || map_y1 >= height || w1 == 0.0f) {
        int uv_out_x = (x & ~1);
        int uv_offset = (y >> 1) * output_linesize_uv + uv_out_x;
        output_uv[uv_offset]     = 128;
        output_uv[uv_offset + 1] = 128;
        return;
    }

    uint8_t* input_u1 = inputs_u[cam1];
    int in_pitch_u1 = input_linesize_u[cam1];
    uint8_t* input_v1 = inputs_v[cam1];
    int in_pitch_v1 = input_linesize_v[cam1];

    int u_offset_in1 = (map_y1 >> 1) * in_pitch_u1 + (map_x1 >> 1);
    int v_offset_in1 = (map_y1 >> 1) * in_pitch_v1 + (map_x1 >> 1);
    
    float u_val = input_u1[u_offset_in1] * w1;
    float v_val = input_v1[v_offset_in1] * w1;

    uint16_t cam2 = entry.cam2;
    if (entry.w2 > 0.0f && cam2 < cam_num) {
        uint16_t map_x2 = entry.x2;
        uint16_t map_y2 = entry.y2;
        if (map_x2 < single_width && map_y2 < height) {
            uint8_t* input_u2 = inputs_u[cam2];
            int in_pitch_u2 = input_linesize_u[cam2];
            uint8_t* input_v2 = inputs_v[cam2];
            int in_pitch_v2 = input_linesize_v[cam2];

            int u_offset_in2 = (map_y2 >> 1) * in_pitch_u2 + (map_x2 >> 1);
            int v_offset_in2 = (map_y2 >> 1) * in_pitch_v2 + (map_x2 >> 1);
            
            u_val += input_u2[u_offset_in2] * entry.w2;
            v_val += input_v2[v_offset_in2] * entry.w2;
        }
    }

    int uv_offset_out = (y >> 1) * output_linesize_uv + (x & ~1);
    output_uv[uv_offset_out]     = (uint8_t)min(255.0f, max(0.0f, u_val));
    output_uv[uv_offset_out + 1] = (uint8_t)min(255.0f, max(0.0f, v_val));
}

extern "C"
void launch_stitch_kernel_with_mapping_table_yuv420p(
    uint8_t** inputs_y, uint8_t** inputs_u, uint8_t** inputs_v,
    int* input_linesize_y, int* input_linesize_u, int* input_linesize_v,
    uint8_t* output_y, uint8_t* output_uv,
    int output_linesize_y, int output_linesize_uv,
    int cam_num, int single_width, int width, int height, 
    const void* mapping_table_ptr,
    cudaStream_t stream1, cudaStream_t stream2) 
{
    int max_threads_per_block;
    cudaDeviceGetAttribute(&max_threads_per_block, cudaDevAttrMaxThreadsPerBlock, 0);
    dim3 block(16, max_threads_per_block / 16);
    dim3 gridY(
        (width + block.x - 1) / block.x,
        (height + block.y - 1) / block.y
    );
    dim3 gridUV(
        (width / 2 + block.x - 1) / block.x,
        (height / 2 + block.y - 1) / block.y
    );

    stitch_kernel_Y_with_mapping_table_yuv420p<<<gridY, block, 0, stream1>>>(
        inputs_y, input_linesize_y,
        output_y, output_linesize_y,
        cam_num, single_width, width, height, mapping_table_ptr);

    stitch_kernel_UV_with_mapping_table_yuv420p<<<gridUV, block, 0, stream2>>>(
        inputs_u, input_linesize_u, inputs_v, input_linesize_v,
        output_uv, output_linesize_uv,
        cam_num, single_width, width, height, mapping_table_ptr);
}
