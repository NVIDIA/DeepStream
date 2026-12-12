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

#ifndef _DSINTERNALMEMORY_H_
#define _DSINTERNALMEMORY_H_

#include <inttypes.h>

typedef struct _DsInternalMemoryPool DsInternalMemoryPool;

DsInternalMemoryPool *DsInternalMemoryPoolInit(uint32_t bsize /*< block size */, 
                                       uint32_t num,  /*< number of blocks */
                                       bool onGPU = false /*< malloc on GPU */);

void *DsInternalMemoryPoolRequest(DsInternalMemoryPool* pool);

void DsInternalMemoryPoolReturn(DsInternalMemoryPool *pool, void *mem);

void DsInternalMemoryPoolDeinit(DsInternalMemoryPool* pool);

#endif
