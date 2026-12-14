/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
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
