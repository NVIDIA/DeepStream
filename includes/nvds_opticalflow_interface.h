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
/**
 * @file
 * <b>NVIDIA DeepStream: Optical flow</b>
 */
/**
 * @defgroup  ee_optical_flow_group Optical Flow API
 *
 * Defines APIs concerning Optical flow.
 *
 * @ingroup NvDsMetaApi
 * @{
 */

#ifndef __NVDS_OF_LIB__
#define __NVDS_OF_LIB__

#ifdef __cplusplus
extern "C" {
#endif

// Opaque pointer
typedef struct NvOpticalFlowCtx NvOpticalFlowCtx;

typedef enum
{
	NVOF_PRESET_LEVEL_FAST,
	NVOF_PRESET_LEVEL_MEDIUM,
	NVOF_PRESET_LEVEL_SLOW,
}NvOpticalFlowPresetLevel;

typedef enum
{
	NVOF_GRID_SIZE_4x4,
}NvOpticalFlowGridSize;

// Init parameters structure as input, required for instantiating dsexample_lib
typedef struct
{
  // expected width of the input frames
  uint processing_width;
  // expected height of the input frames
  uint processing_height;
  // pool size
  uint pool_size;

  // gpu id assigned to the optical flow context
  uint gpu_id;

  bool output_cost;

  NvOpticalFlowPresetLevel preset_level;
  NvOpticalFlowGridSize    grid_size;
} NvOpticalFlowInitParams;

// Output data returned after processing
typedef struct
{
  uint rows;
  uint cols;
  uint elemSize;
  uint costSize;
  void* data;
  void* rgba;
  void* cost;
} NvOpticalFlowOutput;

// Create the library context
NvOpticalFlowCtx * NvOpticalFlowCreate();

// Initialize library context
bool NvOpticalFlowCtxInit(NvOpticalFlowCtx *ctx,
                          NvOpticalFlowInitParams *init_params);

bool NvOpticalFlowExecuteAsync (NvOpticalFlowCtx *ctx, void* nvbuf,
                          int width, int height, NvOpticalFlowOutput* out);

NvOpticalFlowOutput* NvOpticalFlowSynchonize (NvOpticalFlowCtx *ctx);

void NvOpticalFlowFreeData(NvOpticalFlowCtx *ctx, void *data, void *cost);

// Deinitialize library context
void NvOpticalFlowCtxDestroy(NvOpticalFlowCtx *ctx);

#ifdef __cplusplus
}
#endif

#endif //__NVDS_OF_LIB__
/** @} */