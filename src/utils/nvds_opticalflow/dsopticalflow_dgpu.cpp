/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <memory.h>
#include <npp.h>
#include <math.h>
#include <algorithm>
#include <string>
#include <sstream>
#include <fstream>
#include "dsinternalmemory.h"
#include "nvds_opticalflow_interface.h"
#include "nvOpticalFlowCuda.h"
#include "cuda.h"
#include "nvbufsurface.h"

static void *module_p = dlopen("libnvidia-opticalflow.so.1", RTLD_LAZY);

typedef NV_OF_STATUS(NVOFAPI *PFNNvOFAPICreateInstanceCuda)(uint32_t apiVer, NV_OF_CUDA_API_FUNCTION_LIST *cudaOf);

#define NVOF_API_CALL_IN_LOOP(errorCode)                      \
    if (errorCode != NV_OF_SUCCESS)                          \
    {                                                        \
        fprintf(stderr, "ofsdk error at line %d, code %d\n", \
                __LINE__, errorCode);                        \
        break;                                               \
    }

#define CUDA_DRVAPI_CALL_IN_LOOP(cu_status)                          \
    if (cu_status != CUDA_SUCCESS)                                  \
    {                                                               \
        const char *szErrName = NULL;                               \
        cuGetErrorName(cu_status, &szErrName);                      \
        fprintf(stderr, "CUDA driver API Error: at line %d (%s)\n", \
                __LINE__, szErrName);                               \
        break;                                                      \
    }

#define NPP_CALL_IN_LOOP(npp_status) \
  if ((npp_status) != NPP_SUCCESS) { \
    fprintf(stderr, "Error at line %d: NPP Error %d\n", \
            __LINE__, npp_status); \
    break; \
  }


typedef struct
{
    NvOFGPUBufferHandle input[2];
    NvOFGPUBufferHandle output;
    NvOFGPUBufferHandle output_cost_buf;
} NvOFBuffers;

struct NvOpticalFlowCtx
{
    int input_width;
    int input_height;
    int gpu_id;
    DsInternalMemoryPool *outpool;
    DsInternalMemoryPool *costpool;
    NV_OF_CUDA_API_FUNCTION_LIST *of_api;
    NvOFHandle hOf;
    NvOFBuffers buffers;
    CUcontext cu_context;
    CUstream  cu_input_stream;
    CUstream  cu_output_stream;
    uint8_t grid_size;
    uint32_t frames;
    NV_OF_FLOW_VECTOR *flow;
    NV_OF_PERF_LEVEL preset_level;
    NV_OF_BOOL output_cost;
    uint8_t* cost;
    NvOpticalFlowOutput *out;
};

static void UploadData(NvOpticalFlowCtx *ctx, const void *src,
                       int width, int height,  int srcPitch,
                       CUdeviceptr dptr, uint32_t pitch)
{
    do
    {
        if (ctx == NULL || src == NULL) break;
        CUDA_DRVAPI_CALL_IN_LOOP(cuCtxPushCurrent(ctx->cu_context));
        CUDA_MEMCPY2D cuCopy2d;
        memset(&cuCopy2d, 0, sizeof(cuCopy2d));
        cuCopy2d.WidthInBytes = srcPitch;
        cuCopy2d.srcMemoryType = CU_MEMORYTYPE_DEVICE;
        cuCopy2d.srcDevice = (CUdeviceptr) src;
        cuCopy2d.srcPitch = cuCopy2d.WidthInBytes;
        cuCopy2d.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        cuCopy2d.dstDevice = dptr;
        cuCopy2d.dstPitch = pitch;
        cuCopy2d.Height =  height;
        CUDA_DRVAPI_CALL_IN_LOOP(cuMemcpy2DAsync(&cuCopy2d, ctx->cu_input_stream));
        CUDA_DRVAPI_CALL_IN_LOOP(cuCtxPopCurrent(&ctx->cu_context));
    } while (0);
}

static void DownloadData(NvOpticalFlowCtx *ctx, void* dst,
                         int width, int height, int elem_size,
                         CUdeviceptr dptr, uint32_t pitch)
{
    do
    {
        if (ctx == NULL || dst == NULL) break;
        CUDA_DRVAPI_CALL_IN_LOOP(cuCtxPushCurrent(ctx->cu_context));
        CUDA_MEMCPY2D cuCopy2d;
        memset(&cuCopy2d, 0, sizeof(cuCopy2d));
        cuCopy2d.WidthInBytes = width * elem_size;
        cuCopy2d.dstMemoryType = CU_MEMORYTYPE_HOST;
        cuCopy2d.dstHost = dst;
        cuCopy2d.dstPitch = cuCopy2d.WidthInBytes;
        cuCopy2d.srcMemoryType = CU_MEMORYTYPE_DEVICE;
        cuCopy2d.srcDevice = dptr;
        cuCopy2d.srcPitch = pitch;
        cuCopy2d.Height = height;
        CUDA_DRVAPI_CALL_IN_LOOP(cuMemcpy2DAsync(&cuCopy2d, ctx->cu_output_stream));
        CUDA_DRVAPI_CALL_IN_LOOP(cuStreamSynchronize(ctx->cu_output_stream));
        CUDA_DRVAPI_CALL_IN_LOOP(cuCtxPopCurrent(&ctx->cu_context));
    } while (0);
}

static bool OpticalFlowSDKInit(NvOpticalFlowCtx* ctx)
{
    bool ret = false;
    do
    {
        if (ctx == NULL) break;

        CUDA_DRVAPI_CALL_IN_LOOP(cuInit(0));

        CUdevice device = 0;
        CUcontext cuctx = 0;
        CUstream input_stream = 0;
        CUstream output_stream = 0;
        NvOFHandle hof = NULL;

        if (cudaSetDevice(ctx->gpu_id) != cudaSuccess)
        {
          printf("Error: libnvds_opticalflow_dgpu: failed to set GPU_ID to %d\n", ctx->gpu_id);
          return false;
        }
        CUDA_DRVAPI_CALL_IN_LOOP(cuDeviceGet(&device, ctx->gpu_id));
        CUDA_DRVAPI_CALL_IN_LOOP(cuDevicePrimaryCtxRetain(&cuctx, device));
        CUDA_DRVAPI_CALL_IN_LOOP(cuStreamCreate(&input_stream, CU_STREAM_DEFAULT));
        CUDA_DRVAPI_CALL_IN_LOOP(cuStreamCreate(&output_stream, CU_STREAM_DEFAULT));
        NVOF_API_CALL_IN_LOOP(ctx->of_api->nvCreateOpticalFlowCuda(cuctx, &hof));

        NV_OF_INIT_PARAMS ofparams;
        memset(&ofparams, 0, sizeof(ofparams));
        ofparams.width = ctx->input_width;
        ofparams.height = ctx->input_height;
        ofparams.enableExternalHints = NV_OF_FALSE;
        ofparams.enableOutputCost = ctx->output_cost;
        ofparams.hintGridSize = NV_OF_HINT_VECTOR_GRID_SIZE_UNDEFINED;
        ofparams.outGridSize = NV_OF_OUTPUT_VECTOR_GRID_SIZE_4;
        ofparams.mode = NV_OF_MODE_OPTICALFLOW;
        ofparams.perfLevel = ctx->preset_level;
        NVOF_API_CALL_IN_LOOP(ctx->of_api->nvOFInit(hof, &ofparams));
        NVOF_API_CALL_IN_LOOP(ctx->of_api->nvOFSetIOCudaStreams(hof, input_stream, output_stream));

        /* initialization is good so far, then have the context set */
        ctx->hOf = hof;
        ctx->cu_context = cuctx;
        ctx->cu_input_stream = input_stream;
        ctx->cu_output_stream = output_stream;

        NV_OF_BUFFER_DESCRIPTOR desc;
        desc.width = ctx->input_width;
        desc.height = ctx->input_height;
        desc.bufferFormat = NV_OF_BUFFER_FORMAT_NV12;
        desc.bufferUsage = NV_OF_BUFFER_USAGE_INPUT;
        NVOF_API_CALL_IN_LOOP(ctx->of_api->nvOFCreateGPUBufferCuda(ctx->hOf,
                                             &desc,
                                             NV_OF_CUDA_BUFFER_TYPE_CUDEVICEPTR,
                                             &ctx->buffers.input[0]));
        NVOF_API_CALL_IN_LOOP(ctx->of_api->nvOFCreateGPUBufferCuda(ctx->hOf,
                                             &desc,
                                             NV_OF_CUDA_BUFFER_TYPE_CUDEVICEPTR,
                                             &ctx->buffers.input[1]));

        desc.width = (ctx->input_width + ctx->grid_size - 1) / ctx->grid_size;
        desc.height = (ctx->input_height + ctx->grid_size - 1) / ctx->grid_size;
        desc.bufferFormat = NV_OF_BUFFER_FORMAT_SHORT2;
        desc.bufferUsage = NV_OF_BUFFER_USAGE_OUTPUT;
        NVOF_API_CALL_IN_LOOP(ctx->of_api->nvOFCreateGPUBufferCuda(ctx->hOf,
                                             &desc,
                                             NV_OF_CUDA_BUFFER_TYPE_CUDEVICEPTR,
                                             &ctx->buffers.output));
        if (ofparams.enableOutputCost == NV_OF_TRUE) {
            desc.width = (ctx->input_width + ctx->grid_size - 1) / ctx->grid_size;
            desc.height = (ctx->input_height + ctx->grid_size - 1) / ctx->grid_size;
            desc.bufferFormat = NV_OF_BUFFER_FORMAT_UINT8;
            desc.bufferUsage = NV_OF_BUFFER_USAGE_COST;
            NVOF_API_CALL_IN_LOOP(ctx->of_api->nvOFCreateGPUBufferCuda(ctx->hOf,
                                             &desc,
                                             NV_OF_CUDA_BUFFER_TYPE_CUDEVICEPTR,
                                             &ctx->buffers.output_cost_buf));
        }

        ret = true;
    } while (0);

    return ret;
}

NvOpticalFlowCtx *NvOpticalFlowCreate()
{
    void *symbol = dlsym(module_p, "NvOFAPICreateInstanceCuda");
    if (symbol == NULL)
    {
        return NULL;
    }

    NvOpticalFlowCtx *ctx = NULL;

    do
    {
        NV_OF_CUDA_API_FUNCTION_LIST *api;
        api = new NV_OF_CUDA_API_FUNCTION_LIST;
        if (api == NULL)
            break;

        memset((void *)api, 0, sizeof(NV_OF_CUDA_API_FUNCTION_LIST));
        PFNNvOFAPICreateInstanceCuda NvOFAPICreateInstanceCuda = (PFNNvOFAPICreateInstanceCuda)symbol;
        NVOF_API_CALL_IN_LOOP(NvOFAPICreateInstanceCuda(NV_OF_API_VERSION, api));

        ctx = new struct NvOpticalFlowCtx;
        if (ctx)
        {
            ctx->input_width = 0;
            ctx->input_height = 0;
            ctx->gpu_id = 0;
            ctx->outpool = NULL;
            ctx->costpool = NULL;
            ctx->of_api = api;
            ctx->hOf = 0;
            ctx->cu_context = 0;
            ctx->cu_input_stream = ctx->cu_output_stream = 0;
            ctx->grid_size = 0;
            ctx->frames = 0;
            ctx->flow = NULL;
            ctx->cost = NULL;
            ctx->buffers.input[0] = ctx->buffers.input[1] = ctx->buffers.output = ctx->buffers.output_cost_buf = nullptr;
        }

    } while (false);

    return ctx;
}

bool NvOpticalFlowCtxInit(NvOpticalFlowCtx *ctx, NvOpticalFlowInitParams *initParams)
{
    bool ret = false;
    do
    {
        if (initParams == NULL || ctx == NULL)
            break;

        ctx->input_width = initParams->processing_width;
        ctx->input_height = initParams->processing_height;

        switch (initParams->grid_size)
        {
        case NVOF_GRID_SIZE_4x4:
        	ctx->grid_size = 4;
        	break;
        default:
            fprintf(stderr, "OFSDK only supports 4x4 grid for now !!\n");
            return ret;
        	break;
        }

        if (initParams->output_cost) {
            ctx->output_cost = NV_OF_TRUE;
        } else {
            ctx->output_cost = NV_OF_FALSE;
        }

        switch (initParams->preset_level)
        {
        case NVOF_PRESET_LEVEL_SLOW:
        	ctx->preset_level = NV_OF_PERF_LEVEL_SLOW;
        	break;
        case NVOF_PRESET_LEVEL_MEDIUM:
        	ctx->preset_level = NV_OF_PERF_LEVEL_MEDIUM;
        	break;
        case NVOF_PRESET_LEVEL_FAST:
        default:
        	ctx->preset_level = NV_OF_PERF_LEVEL_FAST;
        	break;
        }
        ctx->gpu_id = initParams->gpu_id;

        if (cudaSetDevice(ctx->gpu_id) != cudaSuccess)
        {
          printf("Error: libnvds_opticalflow_dgpu: failed to set GPU_ID to %d\n", ctx->gpu_id);
          return false;
        }
        printf ("libnvds_opticalflow_dgpu: Setting GPU_ID = %d\n", ctx->gpu_id);

        if (ctx->outpool)
            DsInternalMemoryPoolDeinit(ctx->outpool);

        if (ctx->costpool)
            DsInternalMemoryPoolDeinit(ctx->costpool);

        /* the input picture has to be in 8-bit gray scale format */
        int fcols = (initParams->processing_width + ctx->grid_size - 1) / ctx->grid_size;
        int frows = (initParams->processing_height + ctx->grid_size - 1) / ctx->grid_size;

        ctx->outpool = DsInternalMemoryPoolInit(fcols * frows * sizeof(NV_OF_FLOW_VECTOR),
                                                initParams->pool_size, false);
        ctx->flow = new NV_OF_FLOW_VECTOR[fcols*frows];

        if (ctx->output_cost == NV_OF_TRUE) {
            ctx->costpool = DsInternalMemoryPoolInit(fcols * frows * sizeof(uint8_t),
                                                initParams->pool_size, false);
            ctx->cost = new uint8_t[fcols*frows];
        }

        ret = OpticalFlowSDKInit(ctx);
    } while (false);

    return ret;
}

// In case of an actual processing library, processing on data will be completed
// in this function and output will be returned
bool NvOpticalFlowExecuteAsync (NvOpticalFlowCtx *ctx, void *nvbuf,
                          int width, int height, NvOpticalFlowOutput *out)
{
    bool ret = false;
    NvBufSurfaceParams *surfaceList = (NvBufSurfaceParams*)nvbuf;
    do
    {
        if (out == NULL || surfaceList == NULL)
            break;

        /* So far if the input picture size changes without OFSDK re-init,
           we throw an error */
        if (width != ctx->input_width || height != ctx->input_height)
        {
            fprintf(stderr, "Input picture dimension does not match\n");
            break;
        }

        if (cudaSetDevice(ctx->gpu_id) != cudaSuccess)
        {
          printf("Error: libnvds_opticalflow_dgpu: failed to set GPU_ID to %d\n", ctx->gpu_id);
          return false;
        }
        /* index of current input buffer swaps with the previous one */
        int curr = ctx->frames % 2;
        uint32_t pitch;
        CUdeviceptr dptr;

        /* We have previous frame, do optical flow calculation */
        if (ctx->frames)
        {
            NV_OF_CUDA_BUFFER_STRIDE_INFO strideInfo;

            /* upload image data to current buffer of optical flow engine */
            dptr = ctx->of_api->nvOFGPUBufferGetCUdeviceptr(ctx->buffers.input[curr]);
            // TK - ctx->of_api->nvOFGPUBufferCudaGetPitch(ctx->buffers.input[curr], &pitch);
            ctx->of_api->nvOFGPUBufferGetStrideInfo(ctx->buffers.input[curr], &strideInfo);
            pitch = strideInfo.strideInfo[0].strideXInBytes;
            UploadData(ctx, surfaceList->dataPtr, width, height,
                    surfaceList->planeParams.pitch[0], dptr, pitch);

            /* execute optical flow computation */
            NV_OF_EXECUTE_INPUT_PARAMS inparams;
            NV_OF_EXECUTE_OUTPUT_PARAMS outparams;
            memset((void*)&inparams, 0, sizeof(inparams));
            memset((void*)&outparams, 0, sizeof(outparams));
            inparams.inputFrame = ctx->buffers.input[curr^1];
            inparams.referenceFrame = ctx->buffers.input[curr];
            inparams.disableTemporalHints = NV_OF_FALSE;
            inparams.externalHints = NULL;
            outparams.outputBuffer = ctx->buffers.output;
            outparams.outputCostBuffer = ctx->buffers.output_cost_buf;
            NVOF_API_CALL_IN_LOOP(ctx->of_api->nvOFExecute(ctx->hOf,
                                                           &inparams, &outparams));
            ctx->out = out;
#if 0
            /* download the optical flow data */
            dptr = ctx->of_api->nvOFGPUBufferGetCUdeviceptr(ctx->buffers.output);
            ctx->of_api->nvOFGPUBufferGetStrideInfo(ctx->buffers.output, &strideInfo);
            pitch = strideInfo.strideInfo[0].strideXInBytes;

            DownloadData(ctx, ctx->flow, cols, rows, sizeof(NV_OF_FLOW_VECTOR), dptr, pitch);

            out->cols = cols;
            out->rows = rows;
            out->data = DsInternalMemoryPoolRequest(ctx->outpool);
            out->elemSize = sizeof(NV_OF_FLOW_VECTOR);
            if (out->data == NULL)
            {
                printf("Failed to acquire optical flow buffer\n");
                break;
            }

            // Copy INT16 data
            memcpy (out->data, ctx->flow, cols * rows* sizeof(NV_OF_FLOW_VECTOR));
#endif
        }
        else
        {
            NV_OF_CUDA_BUFFER_STRIDE_INFO strideInfo;
            /* this is the first frame, only upload data */
            dptr = ctx->of_api->nvOFGPUBufferGetCUdeviceptr(ctx->buffers.input[curr]);
            // TK - ctx->of_api->nvOFGPUBufferCudaGetPitch(ctx->buffers.input[curr], &pitch);
            ctx->of_api->nvOFGPUBufferGetStrideInfo(ctx->buffers.input[curr], &strideInfo);
            pitch = strideInfo.strideInfo[0].strideXInBytes;
            UploadData(ctx, surfaceList->dataPtr, width, height,
                    surfaceList->planeParams.pitch[0], dptr, pitch);
        }

        ctx->frames++;

        ret = true;
    } while (0);

    return ret;
}

NvOpticalFlowOutput * NvOpticalFlowSynchonize (NvOpticalFlowCtx *ctx)
{
    uint32_t pitch;
    CUdeviceptr dptr;
    int cols = (ctx->input_width + ctx->grid_size - 1) / ctx->grid_size;
    int rows = (ctx->input_height + ctx->grid_size - 1) / ctx->grid_size;
    NV_OF_CUDA_BUFFER_STRIDE_INFO strideInfo;

    if (ctx->frames > 1)
    {
        /* download the optical flow data */
        dptr = ctx->of_api->nvOFGPUBufferGetCUdeviceptr(ctx->buffers.output);
        ctx->of_api->nvOFGPUBufferGetStrideInfo(ctx->buffers.output, &strideInfo);
        pitch = strideInfo.strideInfo[0].strideXInBytes;

        DownloadData(ctx, ctx->flow, cols, rows, sizeof(NV_OF_FLOW_VECTOR), dptr, pitch);

        ctx->out->cols = cols;
        ctx->out->rows = rows;
        ctx->out->data = DsInternalMemoryPoolRequest(ctx->outpool);
        ctx->out->elemSize = sizeof(NV_OF_FLOW_VECTOR);
        if (ctx->out->data == NULL)
        {
            printf("Failed to acquire optical flow buffer\n");
            return NULL;
        }

        // Copy INT16 data
        memcpy (ctx->out->data, ctx->flow, cols * rows * sizeof(NV_OF_FLOW_VECTOR));

        if (ctx->output_cost == NV_OF_TRUE) {
            dptr = ctx->of_api->nvOFGPUBufferGetCUdeviceptr(ctx->buffers.output_cost_buf);
            ctx->of_api->nvOFGPUBufferGetStrideInfo(ctx->buffers.output_cost_buf, &strideInfo);
            pitch = strideInfo.strideInfo[0].strideXInBytes;

            DownloadData(ctx, ctx->cost, cols, rows, sizeof(uint8_t), dptr, pitch);

            ctx->out->cost = DsInternalMemoryPoolRequest(ctx->costpool);
            ctx->out->costSize = sizeof(uint8_t);
            if (ctx->out->cost == NULL) {
                printf("Failed to acquire optical flow cost buffer\n");
                return NULL;
            }

            memcpy (ctx->out->cost, ctx->cost, cols * rows * sizeof(uint8_t));
        }
    }
    else
    {
        return NULL;
    }
    return ctx->out;
}

void NvOpticalFlowFreeData(NvOpticalFlowCtx *ctx, void *data, void *cost)
{
    DsInternalMemoryPoolReturn(ctx->outpool, data);
    if (cost) {
        DsInternalMemoryPoolReturn(ctx->costpool, cost);
    }
}

void NvOpticalFlowCtxDestroy(NvOpticalFlowCtx *ctx)
{
    if (ctx)
    {
        if (ctx->of_api)
        {
            if (ctx->buffers.input[0])
            {
                ctx->of_api->nvOFDestroyGPUBufferCuda(ctx->buffers.input[0]);
            }

            if (ctx->buffers.input[1])
            {
                ctx->of_api->nvOFDestroyGPUBufferCuda(ctx->buffers.input[1]);
            }


            if (ctx->buffers.output)
            {
                ctx->of_api->nvOFDestroyGPUBufferCuda(ctx->buffers.output);
            }

            if (ctx->buffers.output_cost_buf)
            {
                ctx->of_api->nvOFDestroyGPUBufferCuda(ctx->buffers.output_cost_buf);
            }

            ctx->of_api->nvOFDestroy(ctx->hOf);

            delete ctx->of_api;
        }

        if (ctx->cu_input_stream) cuStreamDestroy(ctx->cu_input_stream);
        if (ctx->cu_output_stream) cuStreamDestroy(ctx->cu_output_stream);
        CUdevice device = 0;
        cuDeviceGet(&device, ctx->gpu_id);
        if (ctx->cu_context) cuDevicePrimaryCtxRelease(device);
    }

    DsInternalMemoryPoolDeinit(ctx->outpool);
    if (ctx->output_cost == NV_OF_TRUE) {
        DsInternalMemoryPoolDeinit(ctx->costpool);
    }

    if (ctx->flow) delete [] ctx->flow;
    if (ctx->cost) delete [] ctx->cost;

    delete ctx;
}
