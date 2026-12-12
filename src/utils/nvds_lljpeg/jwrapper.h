/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#ifndef __JWRAPPER_H__
#define __JWRAPPER_H__

#include "jinclude.h"
#include "jpeglib.h"

/* TODO: Modify TEGRA_ACCELERATE macro */
#ifdef TEGRA_ACCELERATE
GLOBAL(void *)
jpegDecoderMgrCreate (j_decompress_ptr cinfo);

GLOBAL(void *)
jpegEncoderMgrCreate (j_compress_ptr cinfo);

GLOBAL(void)
jpegMgrDestroy (j_common_ptr cinfo);

GLOBAL(void)
jpegDestroySurf (void* outsurf);

GLOBAL(boolean)
jpegEncoderGetBits (j_compress_ptr cinfo, unsigned int *numBytesAvailable);

GLOBAL(boolean)
jpegEncoderAccelerationCheck (j_compress_ptr cinfo);

GLOBAL(void)
jpegEncoderSurfaceCheck(j_compress_ptr cinfo);

GLOBAL(boolean)
jpegEncoderCompress(j_compress_ptr cinfo);

GLOBAL(boolean)
jpegDecoderAccelerationCheck (j_decompress_ptr cinfo);

GLOBAL(boolean)
jpegDecoderComplianceCheck (j_decompress_ptr cinfo);

GLOBAL(void)
jpegDecoderResize (j_decompress_ptr cinfo);

GLOBAL(void)
jpegDecoderSurfaceResize (j_decompress_ptr cinfo);

GLOBAL(boolean)
jpegDecoderRender (j_decompress_ptr cinfo, unsigned int *outWidth, unsigned int *outHeight);

GLOBAL(unsigned int)
jpegDecoderRenderWait (j_decompress_ptr cinfo);

GLOBAL(unsigned int)
jpegDecoderOutputHeight (j_decompress_ptr cinfo);

GLOBAL(void)
jpegDecoderSetParams (j_decompress_ptr cinfo);

GLOBAL(void)
jpegEncoderSetBuffer(j_compress_ptr cinfo, unsigned char *buffer);

GLOBAL(void)
jpegDecoderSetBuffer (j_decompress_ptr cinfo,
        const unsigned char *buffer,
        unsigned int bytes_in_buffer);

extern int jWrapperLoadLib(void);

extern void jWrapperCloseLib(void);

GLOBAL(void)
jpegCopyToVendorBuf(j_decompress_ptr cinfo);
#endif /* TEGRA_ACCELERATE */

#endif
