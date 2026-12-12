/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <vpi/Array.h>
#include <vpi/Image.h>
#include <vpi/ImageFormat.h>
#include <vpi/Pyramid.h>
#include <vpi/Status.h>
#include <vpi/Stream.h>
#include <vpi/algo/ConvertImageFormat.h>
#include <vpi/algo/GaussianPyramid.h>
#include <vpi/algo/OpticalFlowDense.h>

#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <memory.h>
#include <npp.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include <string>
#include <iostream>
#include <sstream>
#include <fstream>
#include "dsinternalmemory.h"
#include "nvds_opticalflow_interface.h"
#include "cuda.h"
#include "nvbufsurface.h"
#include "nvbufsurftransform.h"

#if defined(__aarch64__)
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include "cudaEGL.h"
#endif

/* 32-bit float point representation*/
#define BYTE_SIZE_32FC2 8

#define CHECK_STATUS(STMT)                                    \
    do                                                        \
    {                                                         \
        VPIStatus status = (STMT);                            \
        if (status != VPI_SUCCESS)                            \
        {                                                     \
            char buffer[VPI_MAX_STATUS_MESSAGE_LENGTH] = {};  \
            vpiGetLastStatusMessage(buffer, sizeof(buffer));  \
            std::ostringstream ss;                            \
            ss << vpiStatusGetName(status) << ": " << buffer; \
            throw std::runtime_error(ss.str());               \
        }                                                     \
    } while (0);

typedef struct
{
    NvBufSurface *input[2];
    CUeglFrame eglFrame[2];
    CUgraphicsResource pResource[2] = {NULL, NULL};
} NvOFBuffers;

struct NvOpticalFlowCtx
{
    int input_width;
    int input_height;
    int gpu_id;
    DsInternalMemoryPool *outpool;
    NvOFBuffers buffers;
    uint8_t grid_size;
    uint32_t frames;
    NvOpticalFlowOutput *out;

    // VPI objects that will be used
    VPIStream stream         = NULL;
    VPIImage imgPrevFrameBL  = NULL;
    VPIImage imgCurFramePL[2] = {NULL, NULL} ;
    VPIImage imgCurFrameTmp  = NULL;
    VPIImage imgMotionVecBL  = NULL;
    VPIImage imgMotionVecPL  = NULL;
    VPIPayload payload       = NULL;
    VPIOpticalFlowQuality quality;
    int32_t mvWidth;
    int32_t mvHeight;
    int numLevels;
    VPIPyramid prevPyrTmp = NULL;
    VPIPyramid curPyrTmp  = NULL;
    VPIPyramid curPyrBL[2]   = {NULL,NULL};
};

static bool OpticalFlowSDKInit(NvOpticalFlowCtx* ctx)
{
    bool ret = false;
    NvBufSurface *surface = NULL;
    EGLImageKHR eglimage_dst = NULL;
    CUresult status;
    VPIImageData imgData  = {};
    do
    {
        if (ctx == NULL) break;

     ctx->numLevels = 1;
     NvBufSurfaceCreateParams create_params = { 0 };
     create_params.gpuId = ctx->gpu_id;
     create_params.width = ctx->input_width;
     create_params.height = ctx->input_height;
     create_params.size = 0;
     create_params.isContiguous = 1;
     create_params.colorFormat = NVBUF_COLOR_FORMAT_NV12;
     create_params.layout = NVBUF_LAYOUT_PITCH;
     create_params.memType = NVBUF_MEM_DEFAULT;
     memset(&imgData, 0, sizeof(imgData));
     // Create the ctx->stream where processing will happen.
     CHECK_STATUS(vpiStreamCreate(VPI_BACKEND_OFA | VPI_BACKEND_CUDA | VPI_BACKEND_VIC, &ctx->stream));
     imgData.bufferType                  = VPI_IMAGE_BUFFER_CUDA_PITCH_LINEAR;
     imgData.buffer.pitch.format               = VPI_IMAGE_FORMAT_Y8_ER;
     imgData.buffer.pitch.numPlanes            = 1;

     for(int i=0; i<2;i++)
     {
       if (NvBufSurfaceCreate (&ctx->buffers.input[i], 1,
             &create_params) != 0) {
            printf ("Error: Could not allocate internal buffer pool for nvinfer");
         return false;
       }

       surface = ctx->buffers.input[i];

       if (surface->surfaceList[0].mappedAddr.eglImage == NULL)
       {
          NvBufSurfaceMapEglImage (surface, -1);
       }
       eglimage_dst = surface->surfaceList[0].mappedAddr.eglImage;

       status = cuGraphicsEGLRegisterImage(&ctx->buffers.pResource[i], eglimage_dst,
             CU_GRAPHICS_MAP_RESOURCE_FLAGS_NONE);
       if (status != CUDA_SUCCESS)
       {
          printf("cuGraphicsEGLRegisterImage failed: %d\n", status);
          return false;
       }

       status = cuGraphicsResourceGetMappedEglFrame(&ctx->buffers.eglFrame[i], ctx->buffers.pResource[i], 0, 0);
       if (status != CUDA_SUCCESS)
       {
          printf("cuGraphicsSubResourceGetMappedArray failed\n");
       }
       imgData.buffer.pitch.planes[0].width      = surface->surfaceList->planeParams.width[0];
       imgData.buffer.pitch.planes[0].height     = surface->surfaceList->planeParams.height[0];;
       imgData.buffer.pitch.planes[0].pitchBytes = surface->surfaceList->planeParams.pitch[0];
       imgData.buffer.pitch.planes[0].pBase = (VPIByte *) (ctx->buffers.eglFrame[i].frame.pPitch[0]);
       imgData.buffer.pitch.planes[0].offsetBytes = 0;
       CHECK_STATUS(vpiImageCreateWrapper(&imgData, NULL, 0, &ctx->imgCurFramePL[i]));
     }

     // Create Dense Optical Flow payload to be executed on the given backend
     std::vector<int32_t> pyrGridSize(ctx->numLevels, ctx->grid_size); // all levels will have the same grid size

     CHECK_STATUS(vpiCreateOpticalFlowDense(VPI_BACKEND_OFA, ctx->input_width, ctx->input_height, VPI_IMAGE_FORMAT_Y8_ER_BL, &pyrGridSize[0], pyrGridSize.size(), ctx->quality, &ctx->payload));
     // The Dense Optical Flow on NVENC backend expects input to be in block-linear format.
     // Since Convert Image Format algorithm doesn't currently support direct BGR
     // pitch-linear (from OpenCV) to NV12 block-linear conversion, it must be done in two
     // passes, first from BGR/PL to NV12/PL using CUDA, then from NV12/PL to NV12/BL using VIC.
     // The temporary image buffer below will store the intermediate NV12/PL representation.
     CHECK_STATUS(vpiImageCreate(ctx->input_width, ctx->input_height, VPI_IMAGE_FORMAT_Y8_ER, 0, &ctx->imgCurFrameTmp));

     // Now create the final block-linear buffer that'll be used as input to the
     // algorithm.

     CHECK_STATUS(vpiPyramidCreate(ctx->input_width, ctx->input_height, VPI_IMAGE_FORMAT_Y8_ER, pyrGridSize.size(), 0.5, 0, &ctx->prevPyrTmp));
     CHECK_STATUS(vpiPyramidCreate(ctx->input_width, ctx->input_height, VPI_IMAGE_FORMAT_Y8_ER, pyrGridSize.size(), 0.5, 0, &ctx->curPyrTmp));

     CHECK_STATUS(vpiPyramidCreate(ctx->input_width, ctx->input_height, VPI_IMAGE_FORMAT_Y8_ER_BL, pyrGridSize.size(), 0.5, 0, &ctx->curPyrBL[0]));
     CHECK_STATUS(vpiPyramidCreate(ctx->input_width, ctx->input_height, VPI_IMAGE_FORMAT_Y8_ER_BL, pyrGridSize.size(), 0.5, 0, &ctx->curPyrBL[1]));


     // Motion vector image width and height, align to be multiple of 4
     ctx->mvWidth  = (ctx->input_width + ctx->grid_size - 1) / ctx->grid_size;
     ctx->mvHeight = (ctx->input_height + ctx->grid_size -1) / ctx->grid_size;

     // Create the output motion vector buffer
     CHECK_STATUS(vpiImageCreate(ctx->mvWidth, ctx->mvHeight, VPI_IMAGE_FORMAT_2S16_BL, 0, &ctx->imgMotionVecBL));
     CHECK_STATUS(vpiImageCreate(ctx->mvWidth, ctx->mvHeight, VPI_IMAGE_FORMAT_2S16, 0, &ctx->imgMotionVecPL));

     ret = true;
    } while (0);

    return ret;
}

NvOpticalFlowCtx *NvOpticalFlowCreate()
{
    NvOpticalFlowCtx *ctx = NULL;

    ctx = new struct NvOpticalFlowCtx;
    if (ctx)
    {
        ctx->input_width = 0;
        ctx->input_height = 0;
        ctx->gpu_id = 0;
        ctx->outpool = NULL;
        ctx->grid_size = 0;
        ctx->frames = 0;
    }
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

        switch (initParams->preset_level)
        {
        case NVOF_PRESET_LEVEL_SLOW:
            ctx->quality = VPI_OPTICAL_FLOW_QUALITY_HIGH;
            break;
        case NVOF_PRESET_LEVEL_MEDIUM:
            ctx->quality = VPI_OPTICAL_FLOW_QUALITY_MEDIUM;
            break;
        case NVOF_PRESET_LEVEL_FAST:
        default:
            ctx->quality = VPI_OPTICAL_FLOW_QUALITY_LOW;
            break;
        }
        ctx->gpu_id = initParams->gpu_id;

        if (ctx->outpool)
        {
            DsInternalMemoryPoolDeinit(ctx->outpool);
        }

        /* the input picture has to be in 8-bit gray scale format */
        ctx->mvWidth = (initParams->processing_width +  3) / 4;
        ctx->mvHeight = (initParams->processing_height +  3) / 4;

        /* the input picture has to be in 8-bit gray scale format */
        ctx->outpool = DsInternalMemoryPoolInit(ctx->mvWidth * ctx->mvHeight * BYTE_SIZE_32FC2,
                                                initParams->pool_size, false);

        ret = OpticalFlowSDKInit(ctx);
    } while (false);

    return ret;
}

// In case of an actual processing library, processing on data will be completed
// in this function and output will be returned
bool NvOpticalFlowExecuteAsync (NvOpticalFlowCtx *ctx, void *surface_in,
                          int width, int height, NvOpticalFlowOutput *out)
{
    bool ret = false;
    NvBufSurfTransformParams transform_params = {};
    transform_params.transform_flag = 0;
    NvBufSurface temp_surface ;

    temp_surface.gpuId = ctx->gpu_id;
    temp_surface.batchSize = 1;
    temp_surface.numFilled = 1;
    temp_surface.isContiguous = 1;
    temp_surface.memType = NVBUF_MEM_SURFACE_ARRAY;
    temp_surface.surfaceList = (NvBufSurfaceParams *)surface_in;

    do
    {
        if (out == NULL || surface_in == NULL)
            break;

        /* So far if the input picture size changes without OFSDK re-init,
           we throw an error */
        if (width != ctx->input_width || height != ctx->input_height)
        {
            fprintf(stderr, "Input picture dimension does not match\n");
            break;
        }

        /* index of current input buffer swaps with the previous one */
        int curr = ctx->frames % 2;
        NvBufSurfTransform( (NvBufSurface *)&temp_surface, ctx->buffers.input[curr], &transform_params);
        CHECK_STATUS(vpiSubmitConvertImageFormat(ctx->stream, VPI_BACKEND_CUDA, ctx->imgCurFramePL[curr], ctx->imgCurFrameTmp, nullptr));
        CHECK_STATUS(vpiSubmitGaussianPyramidGenerator(ctx->stream, VPI_BACKEND_CUDA, ctx->imgCurFrameTmp, ctx->curPyrTmp,
        VPI_BORDER_CLAMP));
        CHECK_STATUS(vpiSubmitConvertImageFormatPyramid(ctx->stream, VPI_BACKEND_VIC, ctx->curPyrTmp, ctx->curPyrBL[curr], NULL));

        if (ctx->frames)
        {
          //printf("Processing frame %d\n \n", ctx->frames);
          CHECK_STATUS(
            vpiSubmitOpticalFlowDensePyramid(ctx->stream, VPI_BACKEND_OFA, ctx->payload, ctx->curPyrBL[curr^1], ctx->curPyrBL[curr], ctx->imgMotionVecBL));
          //Convert output in BL to PL format.
          CHECK_STATUS(vpiSubmitConvertImageFormat(ctx->stream, VPI_BACKEND_VIC, ctx->imgMotionVecBL, ctx->imgMotionVecPL, NULL));
          // Wait for processing to finish.
          CHECK_STATUS(vpiStreamSync(ctx->stream));
        }

     ctx->out = out;
     ret = true;
    } while (0);
    return ret;
}

NvOpticalFlowOutput * NvOpticalFlowSynchonize (NvOpticalFlowCtx *ctx)
{
     NvOpticalFlowOutput *ptr=NULL;
     int i=0, j=0;
     int16_t *mvdata_ptr=NULL;
     if (ctx->frames)
     {
        VPIImageData mvData = {};
        CHECK_STATUS(vpiImageLockData(ctx->imgMotionVecPL, VPI_LOCK_READ, VPI_IMAGE_BUFFER_HOST_PITCH_LINEAR, &mvData));
        ctx->out->cols = ctx->mvWidth;
        ctx->out->rows = ctx->mvHeight;
        ctx->out->data = DsInternalMemoryPoolRequest(ctx->outpool);
        ctx->out->elemSize = sizeof(int);

        mvdata_ptr = (int16_t *)ctx->out->data;

        for(i=0;i<(ctx->mvWidth)*2;i++)
        {
          for(j=0;j<ctx->mvHeight;j++)
          {
             mvdata_ptr[i+(j*ctx->mvWidth*2)] = *((int16_t *)(((char *)mvData.buffer.pitch.planes[0].pBase)+(2*i+(j*mvData.buffer.pitch.planes[0].pitchBytes))));
          }
        }
       CHECK_STATUS(vpiImageUnlock(ctx->imgMotionVecPL));
       ptr=ctx->out;
     }
     ctx->frames++;
     return ptr;
}

void NvOpticalFlowFreeData(NvOpticalFlowCtx *ctx, void *data, void *cost)
{
    DsInternalMemoryPoolReturn(ctx->outpool, data);
}

void NvOpticalFlowCtxDestroy(NvOpticalFlowCtx *ctx)
{
    CUresult status;
    if (ctx)
    {
        // Destroy all resources used
     vpiStreamDestroy(ctx->stream);
     vpiPayloadDestroy(ctx->payload);

     vpiImageDestroy(ctx->imgPrevFrameBL);
     vpiImageDestroy(ctx->imgCurFrameTmp);
     vpiImageDestroy(ctx->imgMotionVecBL);
     vpiImageDestroy(ctx->imgMotionVecPL);
     vpiPyramidDestroy(ctx->prevPyrTmp);
     vpiPyramidDestroy(ctx->curPyrTmp);

     CUdevice device = 0;
     cuDeviceGet(&device, ctx->gpu_id);

     for(int i=0;i<2;i++) {
       NvBufSurfaceUnMapEglImage(ctx->buffers.input[i], 0);
       NvBufSurfaceDestroy(ctx->buffers.input[i]);
       vpiImageDestroy(ctx->imgCurFramePL[i]);
       vpiPyramidDestroy(ctx->curPyrBL[i]);
          status = cuGraphicsUnregisterResource(ctx->buffers.pResource[i]);
       if (status != CUDA_SUCCESS) {
          printf ("cuGraphicsEGLUnRegisterResource failed: %d \n", status);
       }
     }
    }

    DsInternalMemoryPoolDeinit(ctx->outpool);

    delete ctx;
}
