/*
 * SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#ifndef NVXJITTER_H_
#define NVXJITTER_H_

#include <gst/gst.h>
#include <stdio.h>

typedef struct GstEglJitterTool
{
    gchar *pName;
    guint64 *pTicks;
    guint nTicksMax;
    guint nTickCount;

    guint64 nLastTime;

    gboolean bShow;

#define MAX_JITTER_HISTORY 3000
    double fAvg[MAX_JITTER_HISTORY];
    double fStdDev[MAX_JITTER_HISTORY];
    guint nPos;
} GstEglJitterTool;

GstEglJitterTool *GstEglAllocJitterTool(const char *pName, guint nTicks);
void GstEglFreeJitterTool(GstEglJitterTool *pTool);

void GstEglJitterToolAddPoint(GstEglJitterTool *pTool);
void GstEglJitterToolSetShow(GstEglJitterTool *pTool, gboolean bShow);

void GstEglJitterToolGetAvgs(GstEglJitterTool *pTool, double *pStdDev, double *pAvg,
                          double *pHighest);

#endif

