#include "../../../config/include/config.h"
#include <cuda_runtime.h>
#include <stdint.h>
#include <iostream>
using namespace std;



#define KERNEL_RADIUS 2           
#define KERNEL_SIZE (2*KERNEL_RADIUS + 1)

__constant__ float gauss_kernel[KERNEL_SIZE*KERNEL_SIZE] = {
    // 1, 4, 6, 4, 1,
    // 4,16,24,16, 4,
    // 6,24,36,24, 6,
    // 4,16,24,16, 4,
    // 1, 4, 6, 4, 1
    12, 24, 36, 24, 12,
    24,8,9,8, 24,
    36,9,1,9, 36,
    24,8,9,8, 24,
    12, 24, 36, 24, 12
};

__device__ int get_region_index(int x)
{
    const int region_x0[7] = {2995, 5466, 7539, 10309, 12776, 15349, 17452};
    const int region_x1[7] = {3493, 5834, 7975, 10479, 13018, 15671, 17981};
    for(int r=0;r<7;r++){
        if(x >= region_x0[r] && x < region_x1[r]) return r;
    }
    return -1;
}

__global__ void stitch_kernel_Y_with_mapping_table(
    uint8_t** inputs_y, int* input_linesize_y,
    uint8_t* output_y, int output_linesize_y,
    int cam_num, int single_width, int width, int height,
    const void* mapping_table_ptr)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    
    const MapWeightEntry* mapping_table = (const MapWeightEntry*)mapping_table_ptr;
    // Map is column major: we fetch as x * height + y
    MapWeightEntry entry = mapping_table[x * height + y];
    
    float val_y = 0.0f;
    bool has_data = false;
    
    if (entry.cam1 < cam_num) {
        val_y += inputs_y[entry.cam1][entry.y1 * input_linesize_y[entry.cam1] + entry.x1] * entry.w1;
        has_data = true;
    }
    if (entry.cam2 < cam_num) {
        val_y += inputs_y[entry.cam2][entry.y2 * input_linesize_y[entry.cam2] + entry.x2] * entry.w2;
        has_data = true;
    }

    if (!has_data) {
        output_y[y * output_linesize_y + x] = 255;
        return;
    }

    output_y[y * output_linesize_y + x] = (uint8_t)fminf(fmaxf(val_y, 0.0f), 255.0f);
}

__global__ void stitch_kernel_UV_with_mapping_table(
    uint8_t** inputs_uv, int* input_linesize_uv,
    uint8_t* output_uv, int output_linesize_uv,
    int cam_num, int single_width, int width, int height, 
    const void* mapping_table_ptr)
{
    int x = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    int y = (blockIdx.y * blockDim.y + threadIdx.y) * 2;

    if (x >= width || y >= height) return;

    const MapWeightEntry* mapping_table = (const MapWeightEntry*)mapping_table_ptr;
    // Base mapped region. NV12 maps a 2x2 macro-pixel block to the same coordinate for UV.
    MapWeightEntry entry = mapping_table[x * height + y];

    float val_u = 0.0f;
    float val_v = 0.0f;
    bool has_data = false;

    if (entry.cam1 < cam_num) {
        int uv_offset_in = (entry.y1 / 2) * input_linesize_uv[entry.cam1] + (entry.x1 & ~1);
        val_u += inputs_uv[entry.cam1][uv_offset_in] * entry.w1;
        val_v += inputs_uv[entry.cam1][uv_offset_in + 1] * entry.w1;
        has_data = true;
    }

    if (entry.cam2 < cam_num) {
        int uv_offset_in = (entry.y2 / 2) * input_linesize_uv[entry.cam2] + (entry.x2 & ~1);
        val_u += inputs_uv[entry.cam2][uv_offset_in] * entry.w2;
        val_v += inputs_uv[entry.cam2][uv_offset_in + 1] * entry.w2;
        has_data = true;
    }

    int uv_offset_out = (y / 2) * output_linesize_uv + (x & ~1);

    if (!has_data) {
        output_uv[uv_offset_out]     = 128;
        output_uv[uv_offset_out + 1] = 128;
        return;
    }

    output_uv[uv_offset_out]     = (uint8_t)fminf(fmaxf(val_u, 0.0f), 255.0f);
    output_uv[uv_offset_out + 1] = (uint8_t)fminf(fmaxf(val_v, 0.0f), 255.0f);
}

extern "C"
void launch_stitch_kernel_with_mapping_table(
    uint8_t** inputs_y, uint8_t** inputs_uv,
    int* input_linesize_y, int* input_linesize_uv,
    uint8_t* output_y, uint8_t* output_uv,
    int output_linesize_y, int output_linesize_uv,
    int cam_num, int single_width, int width, int height, const void* mapping_table_ptr,
    cudaStream_t stream1, cudaStream_t stream2) {
    
    int max_threads_per_block;
    cudaDeviceGetAttribute(&max_threads_per_block, cudaDevAttrMaxThreadsPerBlock, 0);
    dim3 block(16, max_threads_per_block / 16);
    dim3 gridY(
        (width + block.x - 1) / block.x,  // 水平方向块数
        (height + block.y - 1) / block.y  // 垂直方向块数
    );
    dim3 gridUV(
        (width / 2 + block.x - 1) / block.x,  // 水平方向块数
        (height / 2 + block.y - 1) / block.y  // 垂直方向块数
    );

    stitch_kernel_Y_with_mapping_table<<<gridY, block, 0, stream1>>>(
        inputs_y, input_linesize_y,
        output_y, output_linesize_y,
        cam_num, single_width, width, height, mapping_table_ptr);

    stitch_kernel_UV_with_mapping_table<<<gridUV, block, 0, stream2>>>(
        inputs_uv, input_linesize_uv,
        output_uv, output_linesize_uv,
        cam_num, single_width, width, height, mapping_table_ptr);
}