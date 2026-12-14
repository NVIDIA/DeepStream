/*
 * jdapistd.c
 *
 * SPDX-License-Identifier: IJG
 *
 * Copyright (C) 1994-1996, Thomas G. Lane.
 * Modified 2002-2013 by Guido Vollbeding.
 * This file is part of the Independent JPEG Group's software.
 * For conditions of distribution and use, see the accompanying README file.
 *
 * NVIDIA modifications (nvJPEG GPU acceleration and Tegra acceleration):
 * Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * This file contains application interface code for the decompression half
 * of the JPEG library.  These are the "standard" API routines that are
 * used in the normal full-decompression case.  They are not used by a
 * transcoding-only application.  Note that if an application links in
 * jpeg_start_decompress, it will end up linking in the entire decompressor.
 * We thus must separate this file from jdapimin.c to avoid linking the
 * whole decompression library into a transcoder.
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
#include "nvbufsurftransform.h"
#endif

/* Forward declarations */
LOCAL(boolean) output_pass_setup JPP((j_decompress_ptr cinfo));

#ifdef GPU_ACCELERATE
extern bool runtime_logs;
#endif


/*
 * Decompression initialization.
 * jpeg_read_header must be completed before calling this.
 *
 * If a multipass operating mode was selected, this will do all but the
 * last pass, and thus may take a great deal of time.
 *
 * Returns FALSE if suspended.  The return value need be inspected only if
 * a suspending data source is used.
 */

GLOBAL(boolean)
jpeg_start_decompress (j_decompress_ptr cinfo)
{
#ifdef TEGRA_ACCELERATE
  cinfo->Vendorbuf_Size = sizeof(NvBufSurface);
#endif

#ifdef GPU_ACCELERATE
  cinfo->max_v_samp_factor = 1;
  cinfo->max_h_samp_factor = 1;
  cinfo->Vendorbuf_Size = sizeof(NvBufSurface);
  return TRUE;
#endif

#ifdef TEGRA_ACCELERATE
  if (cinfo->tegra_acceleration == TRUE)
  {
    jpeg_calc_output_dimensions(cinfo);
    jpegDecoderSetParams(cinfo);

    if (cinfo->tegra_acceleration == TRUE)
      jpegDecoderResize(cinfo);

    if (cinfo->tegra_acceleration)
      jpegDecoderSurfaceResize (cinfo);

    if (cinfo->tegra_acceleration == TRUE)
    {
        return TRUE;
    }
  }
#endif
  if (cinfo->global_state == DSTATE_READY) {
    /* First call: initialize master control, select active modules */
    jinit_master_decompress(cinfo);
    if (cinfo->buffered_image) {
      /* No more work here; expecting jpeg_start_output next */
      cinfo->global_state = DSTATE_BUFIMAGE;
      return TRUE;
    }
    cinfo->global_state = DSTATE_PRELOAD;
  }
  if (cinfo->global_state == DSTATE_PRELOAD) {
    /* If file has multiple scans, absorb them all into the coef buffer */
    if (cinfo->inputctl->has_multiple_scans) {
#ifdef D_MULTISCAN_FILES_SUPPORTED
      for (;;) {
	int retcode;
	/* Call progress monitor hook if present */
	if (cinfo->progress != NULL)
	  (*cinfo->progress->progress_monitor) ((j_common_ptr) cinfo);
	/* Absorb some more input */
	retcode = (*cinfo->inputctl->consume_input) (cinfo);
	if (retcode == JPEG_SUSPENDED)
	  return FALSE;
	if (retcode == JPEG_REACHED_EOI)
	  break;
	/* Advance progress counter if appropriate */
	if (cinfo->progress != NULL &&
	    (retcode == JPEG_ROW_COMPLETED || retcode == JPEG_REACHED_SOS)) {
	  if (++cinfo->progress->pass_counter >= cinfo->progress->pass_limit) {
	    /* jdmaster underestimated number of scans; ratchet up one scan */
	    cinfo->progress->pass_limit += (long) cinfo->total_iMCU_rows;
	  }
	}
      }
#else
      ERREXIT(cinfo, JERR_NOT_COMPILED);
#endif /* D_MULTISCAN_FILES_SUPPORTED */
    }
    cinfo->output_scan_number = cinfo->input_scan_number;
  } else if (cinfo->global_state != DSTATE_PRESCAN)
    ERREXIT1(cinfo, JERR_BAD_STATE, cinfo->global_state);

  /* Perform any dummy output passes, and set up for the final pass */
  return output_pass_setup(cinfo);
}


/*
 * Set up for an output pass, and perform any dummy pass(es) needed.
 * Common subroutine for jpeg_start_decompress and jpeg_start_output.
 * Entry: global_state = DSTATE_PRESCAN only if previously suspended.
 * Exit: If done, returns TRUE and sets global_state for proper output mode.
 *       If suspended, returns FALSE and sets global_state = DSTATE_PRESCAN.
 */

LOCAL(boolean)
output_pass_setup (j_decompress_ptr cinfo)
{
  if (cinfo->global_state != DSTATE_PRESCAN) {
    /* First call: do pass setup */
    (*cinfo->master->prepare_for_output_pass) (cinfo);
    cinfo->output_scanline = 0;
    cinfo->global_state = DSTATE_PRESCAN;
  }
  /* Loop over any required dummy passes */
  while (cinfo->master->is_dummy_pass) {
#ifdef QUANT_2PASS_SUPPORTED
    /* Crank through the dummy pass */
    while (cinfo->output_scanline < cinfo->output_height) {
      JDIMENSION last_scanline;
      /* Call progress monitor hook if present */
      if (cinfo->progress != NULL) {
	cinfo->progress->pass_counter = (long) cinfo->output_scanline;
	cinfo->progress->pass_limit = (long) cinfo->output_height;
	(*cinfo->progress->progress_monitor) ((j_common_ptr) cinfo);
      }
      /* Process some data */
      last_scanline = cinfo->output_scanline;
      (*cinfo->main->process_data) (cinfo, (JSAMPARRAY) NULL,
				    &cinfo->output_scanline, (JDIMENSION) 0);
      if (cinfo->output_scanline == last_scanline)
	return FALSE;		/* No progress made, must suspend */
    }
    /* Finish up dummy pass, and set up for another one */
    (*cinfo->master->finish_output_pass) (cinfo);
    (*cinfo->master->prepare_for_output_pass) (cinfo);
    cinfo->output_scanline = 0;
#else
    ERREXIT(cinfo, JERR_NOT_COMPILED);
#endif /* QUANT_2PASS_SUPPORTED */
  }
  /* Ready for application to drive output pass through
   * jpeg_read_scanlines or jpeg_read_raw_data.
   */
  cinfo->global_state = cinfo->raw_data_out ? DSTATE_RAW_OK : DSTATE_SCANNING;
  return TRUE;
}


/*
 * Read some scanlines of data from the JPEG decompressor.
 *
 * The return value will be the number of lines actually read.
 * This may be less than the number requested in several cases,
 * including bottom of image, data source suspension, and operating
 * modes that emit multiple scanlines at a time.
 *
 * Note: we warn about excess calls to jpeg_read_scanlines() since
 * this likely signals an application programmer error.  However,
 * an oversize buffer (max_lines > scanlines remaining) is not an error.
 */

GLOBAL(JDIMENSION)
jpeg_read_scanlines (j_decompress_ptr cinfo, JSAMPARRAY scanlines,
		     JDIMENSION max_lines)
{
  JDIMENSION row_ctr;

#ifdef TEGRA_ACCELERATE
    if (cinfo->tegra_acceleration == TRUE)
    {
       unsigned int outWidth, outHeight;
       unsigned int scanlinesRead;

       cinfo->tegra_acceleration = jpegDecoderRender(cinfo, &outWidth, &outHeight);
       if (cinfo->tegra_acceleration == TRUE)
       {
         /* output resolution value is slightly different
         * when hardware acceleration is used. The
         * values are updated only when Tegra acceleration is
         * successful
         */
         cinfo->output_width = outWidth;
         cinfo->output_height = outHeight;
         cinfo->output_scanline = 0;
         scanlinesRead = jpegDecoderRenderWait (cinfo);
         cinfo->output_scanline = jpegDecoderOutputHeight(cinfo);
         return scanlinesRead;
       }
     }
#endif

  if (cinfo->global_state != DSTATE_SCANNING)
    ERREXIT1(cinfo, JERR_BAD_STATE, cinfo->global_state);
  if (cinfo->output_scanline >= cinfo->output_height) {
    WARNMS(cinfo, JWRN_TOO_MUCH_DATA);
    return 0;
  }

  /* Call progress monitor hook if present */
  if (cinfo->progress != NULL) {
    cinfo->progress->pass_counter = (long) cinfo->output_scanline;
    cinfo->progress->pass_limit = (long) cinfo->output_height;
    (*cinfo->progress->progress_monitor) ((j_common_ptr) cinfo);
  }

  /* Process some data */
  row_ctr = 0;
  (*cinfo->main->process_data) (cinfo, scanlines, &row_ctr, max_lines);
  cinfo->output_scanline += row_ctr;
  return row_ctr;
}


/*
 * Alternate entry point to read raw data.
 * Processes exactly one iMCU row per call, unless suspended.
 */

GLOBAL(JDIMENSION)
jpeg_read_raw_data (j_decompress_ptr cinfo, JSAMPIMAGE data,
		    JDIMENSION max_lines)
{
  JDIMENSION lines_per_iMCU_row;

#ifdef TEGRA_ACCELERATE
  struct timeval t1, t2;
  double elapsedTime=0;
  if(cinfo->bMeasure_ImageProcessTime)
  {
      gettimeofday(&t1, NULL);
  }
#endif

#ifdef TEGRA_ACCELERATE
  if ((cinfo->tegra_acceleration == TRUE) && (cinfo->b_frametodecode == 1))
  {
    unsigned int outWidth, outHeight;

    cinfo->tegra_acceleration = jpegDecoderRender(cinfo, &outWidth, &outHeight);
    if (cinfo->tegra_acceleration == TRUE)
    {
      /* output resolution value is slightly different
       * when hardware acceleration is used. The
       * values are updated only when Tegra acceleration is
       * successful
       */
      cinfo->output_width = outWidth;
      cinfo->output_height = outHeight;
      cinfo->output_scanline = 0;
    }
  }

  if (cinfo->tegra_acceleration == TRUE)
  {
    unsigned int i = 0;
    unsigned int uv_height = 0;
    unsigned char * y_data = NULL;
    unsigned char * u_data = NULL;
    unsigned char * v_data = NULL;

    unsigned char * p_dest_data = NULL;
    unsigned char * p_U_dest_data = NULL;
    unsigned char * p_V_dest_data = NULL;

    unsigned int v_samp[3], h_samp[3],u_width, v_width;

    v_samp[0] = cinfo->comp_info[0].v_samp_factor;
    v_samp[1] = cinfo->comp_info[1].v_samp_factor;
    v_samp[2] = cinfo->comp_info[2].v_samp_factor;

    h_samp[0] = cinfo->comp_info[0].h_samp_factor;
    h_samp[1] = cinfo->comp_info[1].h_samp_factor;
    h_samp[2] = cinfo->comp_info[2].h_samp_factor;

    u_width = cinfo->output_width >> 1;
    v_width = cinfo->output_width >> 1;

    if((h_samp[0] == h_samp[1]))
    {
        u_width = v_width = cinfo->output_width;
    }

    uv_height = v_samp[0] * DCTSIZE;

    if((v_samp[0] != v_samp[1]))
    {
        uv_height = uv_height >> 1;
    }

 /* Verify that at least one iMCU row can be returned. */
    lines_per_iMCU_row = cinfo->max_v_samp_factor * cinfo->min_DCT_v_scaled_size;

    if (max_lines < lines_per_iMCU_row)
      ERREXIT(cinfo, JERR_BUFFER_SIZE);

    if(cinfo->b_frametodecode == 1)
    {
        jpegDecoderRenderWait (cinfo);

        if(cinfo->bMeasure_ImageProcessTime)
        {
            gettimeofday(&t2, NULL);
            elapsedTime = (t2.tv_sec - t1.tv_sec) * 1000.0;
            elapsedTime += (t2.tv_usec - t1.tv_usec) / 1000.0;
            printf("Decode time = %f\n",elapsedTime);
        }
        if(cinfo->IsVendorbuf)
        {
            jpegCopyToVendorBuf(cinfo);
        }

        cinfo->b_frametodecode = 0;
    }

    if(!(cinfo->IsVendorbuf))
    {
        /* copy data */
        for(i = 0; i < (v_samp[0] * DCTSIZE); i++)
        {
            /* get pixel row source data */
            y_data = ((j_mgr_ptr)cinfo->jpegMgr)->buff[0] + cinfo->pixel_row_cnt * ((j_mgr_ptr)cinfo->jpegMgr)->pitch[0];
            cinfo->pixel_row_cnt++;

            /* get destination pointer */
            p_dest_data = *(data[0] + i);
            /* copy */
            memcpy(p_dest_data, y_data, cinfo->output_width);
        }

        if(cinfo->num_components != 1)
        {
            for(i = 0; i < (uv_height); i++)
            {
                /* get pixel row source data */
                u_data = ((j_mgr_ptr)cinfo->jpegMgr)->buff[2] + cinfo->u_pixel_row_cnt * ((j_mgr_ptr)cinfo->jpegMgr)->pitch[2];
                cinfo->u_pixel_row_cnt++;

                /* get destination pointer */
                p_U_dest_data = *(data[1] + i);

                /* copy */
                memcpy(p_U_dest_data, u_data, u_width);
            }

            for(i = 0; i < (uv_height); i++)
            {
                /* get pixel row source data */
                v_data = ((j_mgr_ptr)cinfo->jpegMgr)->buff[1] + cinfo->v_pixel_row_cnt * ((j_mgr_ptr)cinfo->jpegMgr)->pitch[1];
                cinfo->v_pixel_row_cnt++;

                /* get destination pointer */
                p_V_dest_data = *(data[2] + i);

                /* copy */
                memcpy(p_V_dest_data, v_data, v_width);
            }
        }
    }
    cinfo->output_scanline += lines_per_iMCU_row;
    return lines_per_iMCU_row;
  }
#endif

#ifdef GPU_ACCELERATE
    nvjpegStatus_t err;
    cudaError_t CUerr = cudaSuccess;
    CUerr = cudaSetDevice(cinfo->gpu_id);
    if(CUerr != cudaSuccess)
    {
      printf ("Unable to set device \n");
    }

    /* Verify that at least one iMCU row can be returned. */
    lines_per_iMCU_row = cinfo->max_v_samp_factor * cinfo->min_DCT_v_scaled_size;

    if (max_lines < lines_per_iMCU_row)
      ERREXIT(cinfo, JERR_BUFFER_SIZE);

    if (cinfo->b_frametodecode == TRUE)
    {
      NvBufSurfTransform_Error txerr = NvBufSurfTransformError_Success;
      NvBufSurfaceCreateParams cparams;
      cparams.gpuId = cinfo->gpu_id;
      cparams.width = cinfo->widths[0];
      cparams.height = cinfo->heights[0];
      cparams.size = 0;
      cparams.colorFormat = NVBUF_COLOR_FORMAT_RGB;
      cparams.layout = NVBUF_LAYOUT_PITCH;
      cparams.memType = NVBUF_MEM_CUDA_DEVICE;

      NvBufSurface *surf = NULL;
      NvBufSurfaceCreate (&surf, 1/*num_batched_buffers*/, &cparams);
      NvBufSurface *surface = surf;
      nvjpegImage_t out0 = {0};

      out0.channel[0] = (unsigned char*)cinfo->surf1->surfaceList[0].dataPtr;
      out0.pitch[0] = cinfo->surf1->surfaceList[0].pitch;

      cudaCheckError();

      if ((err = nvjpegDecode(cinfo->nvjpeg_handle, cinfo->nvjpeg_state, (const unsigned char *)cinfo->start_of_data,
              cinfo->inputBuffSize, cinfo->fmt, &out0, cinfo->stream)) != NVJPEG_STATUS_SUCCESS)
      {
        cerr << "Error in nvjpeg decode: #" << err << endl;
      }
      cudaStreamSynchronize(cinfo->stream);

      NvBufSurfTransformConfigParams config_params;
      NvBufSurfTransformParams transform_params;
      cinfo->surf1->numFilled = 1;
      config_params.compute_mode = NvBufSurfTransformCompute_GPU;
      config_params.gpu_id = cinfo->gpu_id;
      config_params.cuda_stream = cinfo->stream;
      txerr = NvBufSurfTransformSetSessionParams(&config_params);
      if (txerr != NvBufSurfTransformError_Success){
        printf("Set session params failed \n");
      }
      transform_params.transform_flag = NVBUFSURF_TRANSFORM_FILTER;
      transform_params.transform_filter = NvBufSurfTransformInter_Nearest;
      txerr = NvBufSurfTransform (cinfo->surf1, surf, &transform_params);
      if (txerr != NvBufSurfTransformError_Success) {
        printf("Transform params failed \n");
        cudaCheckError();
      }

      surface->batchSize = 1;
      surface->numFilled = 1;

      if(cinfo->IsVendorbuf)
      {
        if(cinfo->pVendor_buf)
        {
          memcpy(cinfo->pVendor_buf, surface, sizeof(NvBufSurface));
          free(surface);
        }
      }

      if (runtime_logs)
          printf ("NvJPEG decode complete\n");
      cinfo->b_frametodecode = FALSE;

      g_mutex_lock(&cinfo->q_lck);
      //g_queue_push_head (cinfo->buf_q, surface);

      if (g_queue_get_length (cinfo->buf_q) > 60)
      {
        gpointer retval = g_queue_pop_tail(cinfo->buf_q);
        if (retval == NULL)
          g_print ("This Case Should Not Happen\n");
        NvBufSurface *pop_surface = (NvBufSurface *)retval;
        NvBufSurfaceDestroy (pop_surface);
      }
      g_mutex_unlock(&cinfo->q_lck);
    }

    cinfo->output_scanline += lines_per_iMCU_row;
    return 0;
#endif

  if (cinfo->global_state != DSTATE_RAW_OK)
    ERREXIT1(cinfo, JERR_BAD_STATE, cinfo->global_state);
  if (cinfo->output_scanline >= cinfo->output_height) {
    WARNMS(cinfo, JWRN_TOO_MUCH_DATA);
    return 0;
  }

  /* Call progress monitor hook if present */
  if (cinfo->progress != NULL) {
    cinfo->progress->pass_counter = (long) cinfo->output_scanline;
    cinfo->progress->pass_limit = (long) cinfo->output_height;
    (*cinfo->progress->progress_monitor) ((j_common_ptr) cinfo);
  }

  /* Verify that at least one iMCU row can be returned. */
  lines_per_iMCU_row = cinfo->max_v_samp_factor * cinfo->min_DCT_v_scaled_size;
  if (max_lines < lines_per_iMCU_row)
    ERREXIT(cinfo, JERR_BUFFER_SIZE);

  /* Decompress directly into user's buffer. */
  if (! (*cinfo->coef->decompress_data) (cinfo, data))
    return 0;			/* suspension forced, can do nothing more */

  /* OK, we processed one iMCU row. */
  cinfo->output_scanline += lines_per_iMCU_row;
  return lines_per_iMCU_row;
}


/* Additional entry points for buffered-image mode. */

#ifdef D_MULTISCAN_FILES_SUPPORTED

/*
 * Initialize for an output pass in buffered-image mode.
 */

GLOBAL(boolean)
jpeg_start_output (j_decompress_ptr cinfo, int scan_number)
{
  if (cinfo->global_state != DSTATE_BUFIMAGE &&
      cinfo->global_state != DSTATE_PRESCAN)
    ERREXIT1(cinfo, JERR_BAD_STATE, cinfo->global_state);
  /* Limit scan number to valid range */
  if (scan_number <= 0)
    scan_number = 1;
  if (cinfo->inputctl->eoi_reached &&
      scan_number > cinfo->input_scan_number)
    scan_number = cinfo->input_scan_number;
  cinfo->output_scan_number = scan_number;
  /* Perform any dummy output passes, and set up for the real pass */
  return output_pass_setup(cinfo);
}


/*
 * Finish up after an output pass in buffered-image mode.
 *
 * Returns FALSE if suspended.  The return value need be inspected only if
 * a suspending data source is used.
 */

GLOBAL(boolean)
jpeg_finish_output (j_decompress_ptr cinfo)
{
  if ((cinfo->global_state == DSTATE_SCANNING ||
       cinfo->global_state == DSTATE_RAW_OK) && cinfo->buffered_image) {
    /* Terminate this pass. */
    /* We do not require the whole pass to have been completed. */
    (*cinfo->master->finish_output_pass) (cinfo);
    cinfo->global_state = DSTATE_BUFPOST;
  } else if (cinfo->global_state != DSTATE_BUFPOST) {
    /* BUFPOST = repeat call after a suspension, anything else is error */
    ERREXIT1(cinfo, JERR_BAD_STATE, cinfo->global_state);
  }
  /* Read markers looking for SOS or EOI */
  while (cinfo->input_scan_number <= cinfo->output_scan_number &&
	 ! cinfo->inputctl->eoi_reached) {
    if ((*cinfo->inputctl->consume_input) (cinfo) == JPEG_SUSPENDED)
      return FALSE;		/* Suspend, come back later */
  }
  cinfo->global_state = DSTATE_BUFIMAGE;
  return TRUE;
}

#endif /* D_MULTISCAN_FILES_SUPPORTED */
