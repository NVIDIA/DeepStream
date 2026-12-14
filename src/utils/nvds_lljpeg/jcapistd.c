/*
 * jcapistd.c
 *
 * SPDX-License-Identifier: IJG
 *
 * Copyright (C) 1994-1996, Thomas G. Lane.
 * Modified 2013 by Guido Vollbeding.
 * This file is part of the Independent JPEG Group's software.
 * For conditions of distribution and use, see the accompanying README file.
 *
 * NVIDIA modifications (nvJPEG GPU acceleration and Tegra acceleration):
 * Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * This file contains application interface code for the compression half
 * of the JPEG library.  These are the "standard" API routines that are
 * used in the normal full-compression case.  They are not used by a
 * transcoding-only application.  Note that if an application links in
 * jpeg_start_compress, it will end up linking in the entire compressor.
 * We thus must separate this file from jcapimin.c to avoid linking the
 * whole compression library into a transcoder.
 */

#define JPEG_INTERNALS
#include "jinclude.h"
#include "jpeglib.h"
#include "jwrapper.h"
#include <sys/time.h>

#ifdef TEGRA_ACCELERATE
#include "nvbufsurface.h"
#endif

#ifdef GPU_ACCELERATE
extern int dev_malloc(void **p, size_t s);
extern int dev_free(void *p);

static const char *_cudaGetErrorEnum(nvjpegStatus_t error) {
  switch (error) {
    case NVJPEG_STATUS_SUCCESS:
      return "NVJPEG_STATUS_SUCCESS";

    case NVJPEG_STATUS_NOT_INITIALIZED:
      return "NVJPEG_STATUS_NOT_INITIALIZED";

    case NVJPEG_STATUS_INVALID_PARAMETER:
      return "NVJPEG_STATUS_INVALID_PARAMETER";

    case NVJPEG_STATUS_BAD_JPEG:
      return "NVJPEG_STATUS_BAD_JPEG";

    case NVJPEG_STATUS_JPEG_NOT_SUPPORTED:
      return "NVJPEG_STATUS_JPEG_NOT_SUPPORTED";

    case NVJPEG_STATUS_ALLOCATOR_FAILURE:
      return "NVJPEG_STATUS_ALLOCATOR_FAILURE";

    case NVJPEG_STATUS_EXECUTION_FAILED:
      return "NVJPEG_STATUS_EXECUTION_FAILED";

    case NVJPEG_STATUS_ARCH_MISMATCH:
      return "NVJPEG_STATUS_ARCH_MISMATCH";

    case NVJPEG_STATUS_INTERNAL_ERROR:
      return "NVJPEG_STATUS_INTERNAL_ERROR";
  }

  return "<unknown>";
}

template <typename T>
void check(T result, char const *const func, const char *const file,
           int const line) {
  if (result) {
    fprintf(stderr, "CUDA error at %s:%d code=%d(%s) \"%s\" \n", file, line,
            static_cast<unsigned int>(result), _cudaGetErrorEnum(result), func);
    exit(EXIT_FAILURE);
  }
}
#define checkCudaErrors(val) check((val), #val, __FILE__, __LINE__)
#endif

/*
 * Compression initialization.
 * Before calling this, all parameters and a data destination must be set up.
 *
 * We require a write_all_tables parameter as a failsafe check when writing
 * multiple datastreams from the same compression object.  Since prior runs
 * will have left all the tables marked sent_table=TRUE, a subsequent run
 * would emit an abbreviated stream (no tables) by default.  This may be what
 * is wanted, but for safety's sake it should not be the default behavior:
 * programmers should have to make a deliberate choice to emit abbreviated
 * images.  Therefore the documentation and examples should encourage people
 * to pass write_all_tables=TRUE; then it will take active thought to do the
 * wrong thing.
 */

GLOBAL(void)
jpeg_start_compress (j_compress_ptr cinfo, boolean write_all_tables)
{
  if (cinfo->global_state != CSTATE_START)
    ERREXIT1(cinfo, JERR_BAD_STATE, cinfo->global_state);

  if (write_all_tables)
    jpeg_suppress_tables(cinfo, FALSE);	/* mark all tables to be written */

  /* (Re)initialize error mgr and destination modules */
  (*cinfo->err->reset_error_mgr) ((j_common_ptr) cinfo);
  (*cinfo->dest->init_destination) (cinfo);

#ifdef GPU_ACCELERATE
  int ret = 0;
  encode_params_t params;
  //FILE *fp = fopen ("./image.jpeg", "wb");
  params.huf = 0;
  params.dev = 0;
  params.quality = cinfo->quality;
  nvjpegEncoderParams_t encode_params;
  NvBufSurface *nvbuf_surf = NULL;
  nvbuf_surf = (NvBufSurface *) cinfo->pVendor_buf;
  cudaDeviceProp props;
  cudaGetDeviceProperties(&props, params.dev);

  nvjpegChromaSubsampling_t subsampling;
  if (cinfo->in_color_space == JCS_YCbCr)
      subsampling = NVJPEG_CSS_420;
  if (cinfo->in_color_space == JCS_RGB)
      subsampling = NVJPEG_CSS_444;

  if (cinfo->grayscale == TRUE)
      subsampling = NVJPEG_CSS_GRAY;

  unsigned char * pBuffer = NULL;

  pBuffer = (unsigned char *) nvbuf_surf->surfaceList[0].dataPtr;

  nvjpegImage_t imgdesc;
  int widths[NVJPEG_MAX_COMPONENT];
  int heights[NVJPEG_MAX_COMPONENT];
  widths[0] = nvbuf_surf->surfaceList[0].width;
  heights[0] = nvbuf_surf->surfaceList[0].height;

  if (cinfo->in_color_space == JCS_YCbCr)
  {
      imgdesc =
      {
          {
              pBuffer,
              pBuffer + nvbuf_surf->surfaceList[0].planeParams.offset[1],
              pBuffer + nvbuf_surf->surfaceList[0].planeParams.offset[2]
          },
          {
              (unsigned int)nvbuf_surf->surfaceList[0].pitch,
              (unsigned int)nvbuf_surf->surfaceList[0].pitch/2,
              (unsigned int)nvbuf_surf->surfaceList[0].pitch/2
          }
      };
  }

  if (cinfo->in_color_space == JCS_RGB)
  {
      imgdesc =
      {
          {
              pBuffer,
              nullptr,
              nullptr
          },
          {
              (unsigned int)nvbuf_surf->surfaceList[0].pitch,
              (unsigned int)0,
              (unsigned int)0
          }
      };
  }

  int nReturnCode = 0;

  if (cinfo->nvjpegenc_init == FALSE)
  {
      nvjpegDevAllocator_t dev_allocator = {&dev_malloc, &dev_free};
      checkCudaErrors(nvjpegCreate(NVJPEG_BACKEND_DEFAULT, &dev_allocator, &cinfo->nvjpegenc_handle));
      checkCudaErrors(nvjpegJpegStateCreate(cinfo->nvjpegenc_handle, &cinfo->nvjpegenc_state));
      checkCudaErrors(nvjpegEncoderStateCreate(cinfo->nvjpegenc_handle, &cinfo->encoder_state, NULL));
      cinfo->nvjpegenc_init = TRUE;
  }
  checkCudaErrors(nvjpegEncoderParamsCreate(cinfo->nvjpegenc_handle, &encode_params, NULL));

  // sample input parameters
  checkCudaErrors(nvjpegEncoderParamsSetQuality(encode_params, params.quality, NULL));
  checkCudaErrors(nvjpegEncoderParamsSetOptimizedHuffman(encode_params, params.huf, NULL));
  checkCudaErrors(nvjpegEncoderParamsSetSamplingFactors(encode_params, subsampling, NULL));

  nvjpegOutputFormat_t oformat;
  nvjpegInputFormat_t input_format;
  if (cinfo->in_color_space == JCS_YCbCr)
      oformat = NVJPEG_OUTPUT_YUV;
  if (cinfo->in_color_space == JCS_RGB)
  {
      oformat = NVJPEG_OUTPUT_RGBI;
      input_format = NVJPEG_INPUT_RGBI;
  }


  if (cinfo->in_color_space == JCS_YCbCr)
  {
      checkCudaErrors(nvjpegEncodeYUV(cinfo->nvjpegenc_handle,
                  cinfo->encoder_state,
                  encode_params,
                  &imgdesc,
                  subsampling,
                  widths[0],
                  heights[0],
                  NULL));
  }

  if (cinfo->in_color_space == JCS_RGB)
  {
      checkCudaErrors(nvjpegEncodeImage(cinfo->nvjpegenc_handle,
                  cinfo->encoder_state,
                  encode_params,
                  &imgdesc,
                  input_format,
                  widths[0],
                  heights[0],
                  NULL));
  }

  size_t length;
  checkCudaErrors(nvjpegEncodeRetrieveBitstream(
              cinfo->nvjpegenc_handle,
              cinfo->encoder_state,
              NULL,
              &length,
              NULL));

  if (length > cinfo->dest->free_in_buffer)
    ERREXIT(cinfo, JERR_BUFFER_SIZE);

  checkCudaErrors(nvjpegEncodeRetrieveBitstream(
              cinfo->nvjpegenc_handle,
              cinfo->encoder_state,
              cinfo->dest->next_output_byte,
              &length,
              NULL));

  //checkCudaErrors(cudaFree(pBuffer));
  //cudaFree(pBuffer);

  cinfo->dest->free_in_buffer = cinfo->outputBuffSize - length;

  //fwrite (cinfo->dest->next_output_byte, length, sizeof(char), fp);

  checkCudaErrors(nvjpegEncoderParamsDestroy(encode_params));

  return;

#endif

#ifdef TEGRA_ACCELERATE
  if (cinfo->fd > 0)
  {
    int ret = 0;

    NvBufSurface *nvbuf_surf = NULL;
    ret = NvBufSurfaceFromFd(cinfo->fd, (void**)(&nvbuf_surf));
    if (ret)
    {
      ERREXIT1(cinfo, JERR_BAD_STATE, cinfo->global_state);
    }
    cinfo->pVendor_buf = (unsigned char *)nvbuf_surf;
  }

  if (cinfo->tegra_acceleration)
  {
    cinfo->frame_to_encode = 1;
    cinfo->buf_size_to_encode = cinfo->dest->free_in_buffer;
    cinfo->tegra_acceleration  = jpegEncoderAccelerationCheck(cinfo);
    cinfo->crop_region = cinfo->crop_rect.left | cinfo->crop_rect.top | cinfo->crop_rect.width | cinfo->crop_rect.height;

    if((cinfo->crop_rect.left > cinfo->image_width) ||
       ((cinfo->crop_rect.left + cinfo->crop_rect.width) > cinfo->image_width) ||
       (cinfo->crop_rect.top > cinfo->image_height) ||
       ((cinfo->crop_rect.top + cinfo->crop_rect.height) > cinfo->image_height))
    {
        WARNMS(cinfo, JWRN_INCORRECT_CROP_REGION);
    }
  }

  if(cinfo->tegra_acceleration)
  {
    cinfo->jpegMgr = jpegEncoderMgrCreate(cinfo);
  }

  cinfo->init_encMgr = FALSE;

  if (cinfo->tegra_acceleration) {
    jpegEncoderSetBuffer(cinfo, (unsigned char *) cinfo->dest->next_output_byte);
    jpegEncoderSurfaceCheck(cinfo);
  }
#endif

#ifdef TEGRA_ACCELERATE
  if (!cinfo->tegra_acceleration)
  {
#endif

  /* Perform master selection of active modules */
  jinit_compress_master(cinfo);
  /* Set up for the first pass */
  (*cinfo->master->prepare_for_pass) (cinfo);
  /* Ready for application to drive first pass through jpeg_write_scanlines
   * or jpeg_write_raw_data.
   */
#ifdef TEGRA_ACCELERATE
  }
#endif
  cinfo->next_scanline = 0;
  cinfo->global_state = (cinfo->raw_data_in ? CSTATE_RAW_OK : CSTATE_SCANNING);
}


/*
 * Write some scanlines of data to the JPEG compressor.
 *
 * The return value will be the number of lines actually written.
 * This should be less than the supplied num_lines only in case that
 * the data destination module has requested suspension of the compressor,
 * or if more than image_height scanlines are passed in.
 *
 * Note: we warn about excess calls to jpeg_write_scanlines() since
 * this likely signals an application programmer error.  However,
 * excess scanlines passed in the last valid call are *silently* ignored,
 * so that the application need not adjust num_lines for end-of-image
 * when using a multiple-scanline buffer.
 */

GLOBAL(JDIMENSION)
jpeg_write_scanlines (j_compress_ptr cinfo, JSAMPARRAY scanlines,
		      JDIMENSION num_lines)
{
  JDIMENSION row_ctr, rows_left;

#ifdef TEGRA_ACCELERATE
  if (cinfo->tegra_acceleration == FALSE)
  {
#endif
      if (cinfo->global_state != CSTATE_SCANNING)
          ERREXIT1(cinfo, JERR_BAD_STATE, cinfo->global_state);
#ifdef TEGRA_ACCELERATE
  }
#endif


  if (cinfo->next_scanline >= cinfo->image_height)
    WARNMS(cinfo, JWRN_TOO_MUCH_DATA);

#ifdef TEGRA_ACCELERATE
  if (cinfo->tegra_acceleration == TRUE)
  {
    if (cinfo->tegra_acceleration == TRUE)
      cinfo->tegra_acceleration = jpegEncoderCompress(cinfo);

    if (cinfo->tegra_acceleration)
    {
      cinfo->next_scanline = cinfo->image_height;
      return cinfo->image_height;
    }
  }
#endif

  /* Call progress monitor hook if present */
  if (cinfo->progress != NULL) {
    cinfo->progress->pass_counter = (long) cinfo->next_scanline;
    cinfo->progress->pass_limit = (long) cinfo->image_height;
    (*cinfo->progress->progress_monitor) ((j_common_ptr) cinfo);
  }

  /* Give master control module another chance if this is first call to
   * jpeg_write_scanlines.  This lets output of the frame/scan headers be
   * delayed so that application can write COM, etc, markers between
   * jpeg_start_compress and jpeg_write_scanlines.
   */
  if (cinfo->master->call_pass_startup)
    (*cinfo->master->pass_startup) (cinfo);

  /* Ignore any extra scanlines at bottom of image. */
  rows_left = cinfo->image_height - cinfo->next_scanline;
  if (num_lines > rows_left)
    num_lines = rows_left;

  row_ctr = 0;
  (*cinfo->main->process_data) (cinfo, scanlines, &row_ctr, num_lines);
  cinfo->next_scanline += row_ctr;
  return row_ctr;
}



/* Receive one MCU row data and copy to video surface */
#ifdef TEGRA_ACCELERATE
static void copy2videosurf(j_compress_ptr cinfo, JSAMPIMAGE data,
        JDIMENSION num_lines)
{
    unsigned char *pY_src, *pU_src, *pV_src;
    int j;

    /*copy luma */
    for(j = 0; j < (cinfo->comp_info[0].v_samp_factor * DCTSIZE); j++)
    {
        pY_src = &data[0][j][0];
        memcpy(((j_mgr_ptr)cinfo->jpegMgr)->buff[0], pY_src, (cinfo->image_width));
        ((j_mgr_ptr)cinfo->jpegMgr)->buff[0] += ((j_mgr_ptr)cinfo->jpegMgr)->pitch[0];
    }

    /*copy Cb */
    for(j = 0; j < (cinfo->comp_info[2].v_samp_factor * DCTSIZE); j++)
    {
        pU_src = &data[1][j][0];
        memcpy(((j_mgr_ptr)cinfo->jpegMgr)->buff[2], pU_src,
                (cinfo->image_width / (cinfo->comp_info[0].v_samp_factor/cinfo->comp_info[2].v_samp_factor)));
        ((j_mgr_ptr)cinfo->jpegMgr)->buff[2] += ((j_mgr_ptr)cinfo->jpegMgr)->pitch[2];
    }

    /*copy Cr */
    for(j = 0; j < (cinfo->comp_info[1].v_samp_factor * DCTSIZE); j++)
    {
        pV_src = &data[2][j][0];
        memcpy(((j_mgr_ptr)cinfo->jpegMgr)->buff[1], pV_src,
            (cinfo->image_width / (cinfo->comp_info[0].v_samp_factor/cinfo->comp_info[1].v_samp_factor)));
        ((j_mgr_ptr)cinfo->jpegMgr)->buff[1] += ((j_mgr_ptr)cinfo->jpegMgr)->pitch[1];
    }
}
#endif

/*
 * Alternate entry point to write raw data.
 * Processes exactly one iMCU row per call, unless suspended.
 */

GLOBAL(JDIMENSION)
jpeg_write_raw_data (j_compress_ptr cinfo, JSAMPIMAGE data,
		     JDIMENSION num_lines)
{
  JDIMENSION lines_per_iMCU_row;

#ifdef TEGRA_ACCELERATE
  if (cinfo->tegra_acceleration == FALSE)
  {
#endif
    if (cinfo->global_state != CSTATE_RAW_OK)
      ERREXIT1(cinfo, JERR_BAD_STATE, cinfo->global_state);


    if (cinfo->next_scanline >= cinfo->image_height) {
      WARNMS(cinfo, JWRN_TOO_MUCH_DATA);
      return 0;
    }
#ifdef TEGRA_ACCELERATE
  }
#endif

#ifdef TEGRA_ACCELERATE

  struct timeval t1, t2;
  double elapsedTime=0;

  if(cinfo->bMeasure_ImageProcessTime)
  {
      gettimeofday(&t1, NULL);
  }

  cinfo->outputBuffSize = cinfo->buf_size_to_encode;

  if ((cinfo->tegra_acceleration) == TRUE && (cinfo->frame_to_encode == 1))
  {
    if (cinfo->in_color_space != JCS_RGB)
    {
      if(!cinfo->IsVendorbuf) /* Do not copy nv buf data */
      {
      /* Receive all input raw data and copy to video surface */
          copy2videosurf(cinfo, data, num_lines);
      }
    }

    cinfo->next_scanline += num_lines;

    if (((cinfo->image_height) > (cinfo->next_scanline))
        && (!cinfo->IsVendorbuf)) /* In case of nv buf, we have all the
                                data at first place itself.
                                So do not return from here. */
    {
      return num_lines;
    }

    cinfo->tegra_acceleration = jpegEncoderCompress(cinfo);
    cinfo->frame_to_encode = 0;

    if(cinfo->bMeasure_ImageProcessTime)
    {
        gettimeofday(&t2, NULL);
        elapsedTime = (t2.tv_sec - t1.tv_sec) * 1000.0;
        elapsedTime += (t2.tv_usec - t1.tv_usec) / 1000.0;
        printf("Encode time = %f\n",elapsedTime);
    }

    if((cinfo->tegra_acceleration) == TRUE)
    {
        return num_lines;
    }
  }
#endif

  /* Call progress monitor hook if present */
  if (cinfo->progress != NULL) {
    cinfo->progress->pass_counter = (long) cinfo->next_scanline;
    cinfo->progress->pass_limit = (long) cinfo->image_height;
    (*cinfo->progress->progress_monitor) ((j_common_ptr) cinfo);
  }

  /* Give master control module another chance if this is first call to
   * jpeg_write_raw_data.  This lets output of the frame/scan headers be
   * delayed so that application can write COM, etc, markers between
   * jpeg_start_compress and jpeg_write_raw_data.
   */
  if (cinfo->master->call_pass_startup)
    (*cinfo->master->pass_startup) (cinfo);

  /* Verify that at least one iMCU row has been passed. */
  lines_per_iMCU_row = cinfo->max_v_samp_factor * cinfo->min_DCT_v_scaled_size;
  if (num_lines < lines_per_iMCU_row)
    ERREXIT(cinfo, JERR_BUFFER_SIZE);

  /* Directly compress the row. */
  if (! (*cinfo->coef->compress_data) (cinfo, data)) {
    /* If compressor did not consume the whole row, suspend processing. */
    return 0;
  }

  /* OK, we processed one iMCU row. */
  cinfo->next_scanline += lines_per_iMCU_row;
  return lines_per_iMCU_row;
}
