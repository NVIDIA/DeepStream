/*
 * jdapimin.c
 *
 * SPDX-License-Identifier: IJG
 *
 * Copyright (C) 1994-1998, Thomas G. Lane.
 * Modified 2009-2020 by Guido Vollbeding.
 * This file is part of the Independent JPEG Group's software.
 * For conditions of distribution and use, see the accompanying README file.
 *
 * NVIDIA modifications (nvJPEG GPU acceleration, Tegra acceleration,
 * JPEG_LIB_VERSION check removed and caller-set out_color_space kept):
 * Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * This file contains application interface code for the decompression half
 * of the JPEG library.  These are the "minimum" API routines that may be
 * needed in either the normal full-decompression case or the
 * transcoding-only case.
 *
 * Most of the routines intended to be called directly by an application
 * are in this file or in jdapistd.c.  But also see jcomapi.c for routines
 * shared by compression and decompression, and jdtrans.c for the transcoding
 * case.
 */

#define JPEG_INTERNALS
#include "jinclude.h"
#include "jpeglib.h"
#include "jwrapper.h"

#ifdef GPU_ACCELERATE
#include <sys/types.h>
#include <sys/stat.h>
#endif

#ifdef TEGRA_ACCELERATE
/* Assume max compressed image size of 16MB */
#define MAX_FRAME_SIZE (16 * 1024 * 1024)

typedef struct {
  struct jpeg_source_mgr pub;	/* public fields */
  FILE * infile;		/* source stream */
  JOCTET * buffer;		/* start of buffer */
  boolean start_of_file;	/* have we gotten any data yet? */
} my_source_mgr;
typedef my_source_mgr * my_src_ptr;
#endif


#ifdef TEGRA_ACCELERATE
GLOBAL(void)
jpeg_set_hardware_acceleration_parameters_dec (j_decompress_ptr cinfo,
                                      boolean hw_acceleration,
                                      unsigned int defaultBuffSize,
                                      unsigned int defaultWidth,
                                      unsigned int defaultHeight,
                                      unsigned int defaultBitstreamBuffSize,
                                      boolean rgb565)
{
  if (defaultBuffSize < 4096)
    defaultBuffSize = 4096;

  cinfo->tegra_acceleration = hw_acceleration;
  cinfo->inputBuffSize = defaultBuffSize;

  if (hw_acceleration == TRUE)
  {
    cinfo->rgb565 = rgb565;
    cinfo->initWidth = defaultWidth;
    cinfo->initHeight = defaultHeight;
    cinfo->initBitstreamBuffer = defaultBitstreamBuffSize;
  }
  return;
}
#endif

#ifdef GPU_ACCELERATE
int dev_malloc(void** p, size_t s)
{
    return (int)cudaMalloc (p, s);
}

int dev_free(void* p)
{
    return (int)cudaFree(p);
}
#endif

/*
 * Initialization of a JPEG decompression object.
 * The error manager must already be set up (in case memory manager fails).
 */

GLOBAL(void)
jpeg_CreateDecompress (j_decompress_ptr cinfo, int version, size_t structsize)
{
  int i;

  /* Guard against version mismatches between library and caller. */
  cinfo->mem = NULL;		/* so jpeg_destroy knows mem mgr not called */
  if (structsize != SIZEOF(struct jpeg_decompress_struct))
    ERREXIT2(cinfo, JERR_BAD_STRUCT_SIZE, 
	     (int) SIZEOF(struct jpeg_decompress_struct), (int) structsize);
  /* For debugging purposes, we zero the whole master structure.
   * But the application has already set the err pointer, and may have set
   * client_data, so we have to save and restore those fields.
   * Note: if application hasn't set client_data, tools like Purify may
   * complain here.
   */
  {
    struct jpeg_error_mgr * err = cinfo->err;
    void * client_data = cinfo->client_data; /* ignore Purify complaint here */
    MEMZERO(cinfo, SIZEOF(struct jpeg_decompress_struct));
    cinfo->err = err;
    cinfo->client_data = client_data;
  }
  cinfo->is_decompressor = TRUE;

  /* Initialize a memory manager instance for this object */
  jinit_memory_mgr((j_common_ptr) cinfo);

  /* Zero out pointers to permanent structures. */
  cinfo->progress = NULL;
  cinfo->src = NULL;

  for (i = 0; i < NUM_QUANT_TBLS; i++)
    cinfo->quant_tbl_ptrs[i] = NULL;

  for (i = 0; i < NUM_HUFF_TBLS; i++) {
    cinfo->dc_huff_tbl_ptrs[i] = NULL;
    cinfo->ac_huff_tbl_ptrs[i] = NULL;
  }

  /* Initialize marker processor so application can override methods
   * for COM, APPn markers before calling jpeg_read_header.
   */
  cinfo->marker_list = NULL;

#ifdef TEGRA_ACCELERATE
   cinfo->marker_list = (jpeg_saved_marker_ptr)
      malloc(16 * sizeof(struct jpeg_marker_struct));

   memset(cinfo->marker_list, 0, (16 * sizeof(struct jpeg_marker_struct)));
#endif
  jinit_marker_reader(cinfo);

  /* And initialize the overall input controller. */
  jinit_input_controller(cinfo);

#ifdef TEGRA_ACCELERATE
  /* Initialize to False. App can set the right value */
  cinfo->tegra_acceleration = FALSE;
  cinfo->rgb565 = FALSE;
  cinfo->initWidth = 0;
  cinfo->initHeight = 0;
  cinfo->initBitstreamBuffer = 0;
  cinfo->inputBuffSize = 4096;

  cinfo->b_frametodecode = TRUE;
  cinfo->pixel_row_cnt = 0;
  cinfo->u_pixel_row_cnt = 0;
  cinfo->v_pixel_row_cnt = 0;
  cinfo->jpegMgr = NULL;
  cinfo->buffer_in_use = FALSE;
  cinfo->input_frame_buf = NULL;
  cinfo->fd = -1;
  cinfo->bMeasure_ImageProcessTime = FALSE;
#endif
#ifdef GPU_ACCELERATE
  cinfo->b_frametodecode = TRUE;
  cinfo->nvjpegdec_init = FALSE;
#endif

  /* OK, I'm ready */
  cinfo->global_state = DSTATE_START;
#ifdef TEGRA_ACCELERATE
/* set acceleration by default. application can overwrite this */
  jpeg_set_hardware_acceleration_parameters_dec (cinfo, TRUE, 12*1024*1024, 0, 0, 0, 0 /*rgb565*/);
#endif

}


/*
 * Destruction of a JPEG decompression object
 */

GLOBAL(void)
jpeg_destroy_decompress (j_decompress_ptr cinfo)
{
#ifdef TEGRA_ACCELERATE
  if(cinfo->marker_list)
  {
    free(cinfo->marker_list);
    cinfo->marker_list = NULL;
  }

  if(cinfo->input_frame_buf)
   {
    cinfo->input_frame_buf = NULL; /* This memory is freed in alloc_free(). Setting it to NULL*/
   }
#endif
#ifdef GPU_ACCELERATE
  if (cinfo->surf1)
    NvBufSurfaceDestroy(cinfo->surf1);
  cinfo->surf1 = NULL;
#endif
  jpeg_destroy((j_common_ptr) cinfo); /* use common routine */
}


/*
 * Abort processing of a JPEG decompression operation,
 * but don't destroy the object itself.
 */

GLOBAL(void)
jpeg_abort_decompress (j_decompress_ptr cinfo)
{
  jpeg_abort((j_common_ptr) cinfo); /* use common routine */
}


/*
 * Set default decompression parameters.
 */

LOCAL(void)
default_decompress_parms (j_decompress_ptr cinfo)
{
  int cid0, cid1, cid2, cid3;

  /* Guess the input colorspace, and set output colorspace accordingly. */
  /* Note application may override our guesses. */
  switch (cinfo->num_components) {
  case 1:
    cinfo->jpeg_color_space = JCS_GRAYSCALE;
    cinfo->out_color_space = JCS_GRAYSCALE;
    break;

  case 3:
    cid0 = cinfo->comp_info[0].component_id;
    cid1 = cinfo->comp_info[1].component_id;
    cid2 = cinfo->comp_info[2].component_id;

    /* For robust detection of standard colorspaces
     * regardless of the presence of special markers,
     * check component IDs from SOF marker first.
     */
    if      (cid0 == 0x01 && cid1 == 0x02 && cid2 == 0x03)
      cinfo->jpeg_color_space = JCS_YCbCr;
    else if (cid0 == 0x01 && cid1 == 0x22 && cid2 == 0x23)
      cinfo->jpeg_color_space = JCS_BG_YCC;
    else if (cid0 == 0x52 && cid1 == 0x47 && cid2 == 0x42)
      cinfo->jpeg_color_space = JCS_RGB;	/* ASCII 'R', 'G', 'B' */
    else if (cid0 == 0x72 && cid1 == 0x67 && cid2 == 0x62)
      cinfo->jpeg_color_space = JCS_BG_RGB;	/* ASCII 'r', 'g', 'b' */
    else if (cinfo->saw_JFIF_marker)
      cinfo->jpeg_color_space = JCS_YCbCr;	/* assume it's YCbCr */
    else if (cinfo->saw_Adobe_marker) {
      switch (cinfo->Adobe_transform) {
      case 0:
	cinfo->jpeg_color_space = JCS_RGB;
	break;
      case 1:
	cinfo->jpeg_color_space = JCS_YCbCr;
	break;
      default:
	WARNMS1(cinfo, JWRN_ADOBE_XFORM, cinfo->Adobe_transform);
	cinfo->jpeg_color_space = JCS_YCbCr;	/* assume it's YCbCr */
      }
    } else {
      TRACEMS3(cinfo, 1, JTRC_UNKNOWN_IDS, cid0, cid1, cid2);
      cinfo->jpeg_color_space = JCS_YCbCr;	/* assume it's YCbCr */
    }
    /* Always guess RGB is proper output colorspace. */
#ifdef TEGRA_ACCELERATE
    if (cinfo->rgb565 == TRUE)
        cinfo->out_color_space = JCS_RGB_565;
    else
#endif
    /* Default to RGB only if not set already
     * Do not change if already set to JCS_YCbCr for YUV output
     * Needed in jpegDecoderMgrCreate for VideoSurfaceCreate or OutputSurfaceCreate */
    if(cinfo->out_color_space == JCS_UNKNOWN)
        cinfo->out_color_space = JCS_RGB;
    break;

  case 4:
    cid0 = cinfo->comp_info[0].component_id;
    cid1 = cinfo->comp_info[1].component_id;
    cid2 = cinfo->comp_info[2].component_id;
    cid3 = cinfo->comp_info[3].component_id;

    /* For robust detection of standard colorspaces
     * regardless of the presence of special markers,
     * check component IDs from SOF marker first.
     */
    if      (cid0 == 0x01 && cid1 == 0x02 && cid2 == 0x03 && cid3 == 0x04)
      cinfo->jpeg_color_space = JCS_YCCK;
    else if (cid0 == 0x43 && cid1 == 0x4D && cid2 == 0x59 && cid3 == 0x4B)
      cinfo->jpeg_color_space = JCS_CMYK;   /* ASCII 'C', 'M', 'Y', 'K' */
    else if (cinfo->saw_Adobe_marker) {
      switch (cinfo->Adobe_transform) {
      case 0:
	cinfo->jpeg_color_space = JCS_CMYK;
	break;
      case 2:
	cinfo->jpeg_color_space = JCS_YCCK;
	break;
      default:
	WARNMS1(cinfo, JWRN_ADOBE_XFORM, cinfo->Adobe_transform);
	cinfo->jpeg_color_space = JCS_YCCK;	/* assume it's YCCK */
      }
    } else {
      /* Unknown IDs and no special markers, assume straight CMYK. */
      cinfo->jpeg_color_space = JCS_CMYK;
    }
    cinfo->out_color_space = JCS_CMYK;
    break;

  default:
    cinfo->jpeg_color_space = JCS_UNKNOWN;
    cinfo->out_color_space = JCS_UNKNOWN;
  }

  /* Set defaults for other decompression parameters. */
  cinfo->scale_num = cinfo->block_size;		/* 1:1 scaling */
  cinfo->scale_denom = cinfo->block_size;
  cinfo->output_gamma = 1.0;
  cinfo->buffered_image = FALSE;
  cinfo->raw_data_out = FALSE;
  cinfo->dct_method = JDCT_DEFAULT;
  cinfo->do_fancy_upsampling = TRUE;
  cinfo->do_block_smoothing = TRUE;
  cinfo->quantize_colors = FALSE;
  /* We set these in case application only sets quantize_colors. */
  cinfo->dither_mode = JDITHER_FS;
#ifdef QUANT_2PASS_SUPPORTED
  cinfo->two_pass_quantize = TRUE;
#else
  cinfo->two_pass_quantize = FALSE;
#endif
  cinfo->desired_number_of_colors = 256;
  cinfo->colormap = NULL;
  /* Initialize for no mode change in buffered-image mode. */
  cinfo->enable_1pass_quant = FALSE;
  cinfo->enable_external_quant = FALSE;
  cinfo->enable_2pass_quant = FALSE;
}


/*
 * Decompression startup: read start of JPEG datastream to see what's there.
 * Need only initialize JPEG object and supply a data source before calling.
 *
 * This routine will read as far as the first SOS marker (ie, actual start of
 * compressed data), and will save all tables and parameters in the JPEG
 * object.  It will also initialize the decompression parameters to default
 * values, and finally return JPEG_HEADER_OK.  On return, the application may
 * adjust the decompression parameters and then call jpeg_start_decompress.
 * (Or, if the application only wanted to determine the image parameters,
 * the data need not be decompressed.  In that case, call jpeg_abort or
 * jpeg_destroy to release any temporary space.)
 * If an abbreviated (tables only) datastream is presented, the routine will
 * return JPEG_HEADER_TABLES_ONLY upon reaching EOI.  The application may then
 * re-use the JPEG object to read the abbreviated image datastream(s).
 * It is unnecessary (but OK) to call jpeg_abort in this case.
 * The JPEG_SUSPENDED return code only occurs if the data source module
 * requests suspension of the decompressor.  In this case the application
 * should load more source data and then re-call jpeg_read_header to resume
 * processing.
 * If a non-suspending data source is used and require_image is TRUE, then the
 * return code need not be inspected since only JPEG_HEADER_OK is possible.
 *
 * This routine is now just a front end to jpeg_consume_input, with some
 * extra error checking.
 */

GLOBAL(int)
jpeg_read_header (j_decompress_ptr cinfo, boolean require_image)
{
  int retcode;

  if (cinfo->global_state != DSTATE_START &&
      cinfo->global_state != DSTATE_INHEADER)
    ERREXIT1(cinfo, JERR_BAD_STATE, cinfo->global_state);

  retcode = jpeg_consume_input(cinfo);

  switch (retcode) {
  case JPEG_REACHED_SOS:
    retcode = JPEG_HEADER_OK;
    break;
  case JPEG_REACHED_EOI:
    if (require_image)		/* Complain if application wanted an image */
      ERREXIT(cinfo, JERR_NO_IMAGE);
    /* Reset to start state; it would be safer to require the application to
     * call jpeg_abort, but we can't change it now for compatibility reasons.
     * A side effect is to free any temporary memory (there shouldn't be any).
     */
    jpeg_abort((j_common_ptr) cinfo); /* sets state = DSTATE_START */
    retcode = JPEG_HEADER_TABLES_ONLY;
    break;
  case JPEG_SUSPENDED:
    /* no work */
    break;
  }

  return retcode;
}

#ifdef GPU_ACCELERATE
bool runtime_logs = FALSE;
void __attribute__ ((constructor)) lljpegdec_init(void);
void __attribute__ ((constructor)) lljpegdec_init(void)
{
    struct stat file_stats;
    if (stat("/tmp/jpegdec_logs", &file_stats) != 0)
        runtime_logs = FALSE;
    else
        runtime_logs = TRUE;
}
#endif


/*
 * Consume data in advance of what the decompressor requires.
 * This can be called at any time once the decompressor object has
 * been created and a data source has been set up.
 *
 * This routine is essentially a state machine that handles a couple
 * of critical state-transition actions, namely initial setup and
 * transition from header scanning to ready-for-start_decompress.
 * All the actual input is done via the input controller's consume_input
 * method.
 */

GLOBAL(int)
jpeg_consume_input (j_decompress_ptr cinfo)
{
  int retcode = JPEG_SUSPENDED;
#ifdef TEGRA_ACCELERATE
  const JOCTET * start_input_byte = NULL;
  size_t bytes_in_total = 0;
  unsigned int fillframedone = 0;
#endif

  /* NB: every possible DSTATE value should be listed in this switch */
  switch (cinfo->global_state) {
  case DSTATE_START:
    /* Start-of-datastream actions: reset appropriate modules */
    (*cinfo->inputctl->reset_input_controller) (cinfo);
    /* Initialize application's data source module */
    (*cinfo->src->init_source) (cinfo);
    cinfo->global_state = DSTATE_INHEADER;

/* This state indicates start of new decompression operation.
 * Reset the variables required for hw aceleration for next
   decompression operation. */
#ifdef TEGRA_ACCELERATE
    cinfo->b_frametodecode = TRUE;
    cinfo->pixel_row_cnt = 0;
    cinfo->u_pixel_row_cnt = 0;
    cinfo->v_pixel_row_cnt = 0;
    cinfo->input_frame_buf = NULL;
#endif
#ifdef GPU_ACCELERATE
    cinfo->b_frametodecode = TRUE;
#endif

    /*FALLTHROUGH*/
  case DSTATE_INHEADER:
#ifdef TEGRA_ACCELERATE
    if (cinfo->tegra_acceleration) {
      if(cinfo->src->bytes_in_buffer == 0) {
        if(!(cinfo->src->fill_input_buffer) (cinfo)) {
          cinfo->tegra_acceleration = FALSE;
        }
        bytes_in_total = cinfo->src->bytes_in_buffer;
      }
      else { /* accumulate frame */
        do {
          copy_buff(cinfo, cinfo->src->next_input_byte, cinfo->src->bytes_in_buffer,
              bytes_in_total, &fillframedone);
          bytes_in_total += cinfo->src->bytes_in_buffer;
          if(fillframedone) {
            break;
          }
          if(bytes_in_total > MAX_FRAME_SIZE){
            ERREXIT(cinfo, JERR_TOO_MUCH_DATA);
          }
        } while((cinfo->src->fill_input_buffer) (cinfo));
      }
    }

    if(cinfo->tegra_acceleration) {
      /* Need the pointer to start of buffer and size info for hw acc */
      start_input_byte = cinfo->src->next_input_byte;
      cinfo->src->bytes_in_buffer = bytes_in_total;
    }
#endif
    retcode = (*cinfo->inputctl->consume_input) (cinfo);
    if (retcode == JPEG_REACHED_SOS) { /* Found SOS, prepare to decompress */
      /* Set up default parameters based on header data */
      default_decompress_parms(cinfo);
      /* Set global state: ready for start_decompress */
      cinfo->global_state = DSTATE_READY;
    }
#ifdef TEGRA_ACCELERATE
    if(cinfo->tegra_acceleration)
      cinfo->tegra_acceleration = jpegDecoderAccelerationCheck(cinfo);

    if(cinfo->tegra_acceleration) {
      int err = jWrapperLoadLib(); /* Load the underlying library for hw-acc*/
      if (err == 0) {
          cinfo->tegra_acceleration = FALSE;
          ERREXIT(cinfo, JERR_TEGRA_ACCELERATION_LOADLIB_FAIL);
      }

      /* Initialize the decoder and get ready for decode */
      if(cinfo->tegra_acceleration && cinfo->jpegMgr == NULL)
        cinfo->jpegMgr = jpegDecoderMgrCreate(cinfo);

      if(cinfo->tegra_acceleration) {
        jpegDecoderSetBuffer(cinfo, start_input_byte, bytes_in_total);
        cinfo->tegra_acceleration = jpegDecoderComplianceCheck(cinfo);
      }
    }
#endif

#ifdef GPU_ACCELERATE
    if (cinfo->nvjpegdec_init == 0)
    {
      cinfo->batch_size = 1;
      cudaDeviceProp props;
      cudaSetDevice(cinfo->gpu_id);
      cudaCheckError();
      cudaGetDeviceProperties(&props, cinfo->gpu_id);
      cudaCheckError();
      printf("Using GPU %d (%s, %d SMs, %d th/SM max, CC %d.%d, ECC %s)\n",
          cinfo->gpu_id, props.name, props.multiProcessorCount,
          props.maxThreadsPerMultiProcessor,
          props.major, props.minor,
          props.ECCEnabled?"on":"off");
      cinfo->fmt = NVJPEG_OUTPUT_RGBI;
      nvjpegDevAllocator_t dev_allocator = {&dev_malloc, &dev_free};
      nvjpegCheckError(nvjpegCreate(NVJPEG_BACKEND_DEFAULT, &dev_allocator, &cinfo->nvjpeg_handle));
      nvjpegCheckError(nvjpegJpegStateCreate(cinfo->nvjpeg_handle, &cinfo->nvjpeg_state)); 

      cinfo->file_len.resize(cinfo->batch_size);
      cinfo->widths.resize(cinfo->batch_size);
      cinfo->heights.resize(cinfo->batch_size);

      cudaStreamCreateWithFlags(&cinfo->stream, cudaStreamNonBlocking);
      cudaCheckError();

      cinfo->buf_q = g_queue_new();
      g_mutex_init(&cinfo->q_lck);
      cudaStreamCreateWithFlags(&(cinfo->cuda_stream), cudaStreamNonBlocking);
      cudaCheckError();

      // output buffers
      cinfo->iout.resize(cinfo->batch_size);
      // output buffer sizes, for convenience
      cinfo->isz.resize(cinfo->batch_size);

      for (int i = 0; i < cinfo->iout.size(); i++)
      {
        for (int c = 0; c < NVJPEG_MAX_COMPONENT; c++)
        {
          cinfo->iout[i].channel[c] = NULL;
          cinfo->iout[i].pitch[c] = 0;
          cinfo->isz[i].pitch[c] = 0;
        }
      }
      cinfo->nvjpegdec_init = 1;
    }
#endif

#ifdef GPU_ACCELERATE
    int widths[NVJPEG_MAX_COMPONENT];
    int heights[NVJPEG_MAX_COMPONENT];
    unsigned char *data;
    unsigned int nbytes;
    nvjpegStatus_t err;
    int channels;
    nvjpegChromaSubsampling_t subsampling;
    NvBufSurfaceCreateParams cparams;
    data = (unsigned char *) cinfo->start_of_data;
    nbytes = cinfo->inputBuffSize;

    err = nvjpegGetImageInfo(cinfo->nvjpeg_handle, (unsigned char*)data, nbytes, &channels, &subsampling, widths, heights);
    if (err)
    {
      cout << "Cannot decode JPEG header: #" << endl;
    }

    cinfo->widths[0] = widths[0];
    cinfo->heights[0] = heights[0];


    //std::cout << "width =  " << widths[0] << " height = " << heights[0] << std::endl;
    if (runtime_logs)
    {
        switch (subsampling)
        {
            case NVJPEG_CSS_444:
                std::cout << "YUV 4:4:4 chroma subsampling" << std::endl;
                break;
            case NVJPEG_CSS_440:
                std::cout << "YUV 4:4:0 chroma subsampling" << std::endl;
                break;
            case NVJPEG_CSS_422:
                std::cout << "YUV 4:2:2 chroma subsampling" << std::endl;
                break;
            case NVJPEG_CSS_420:
                std::cout << "YUV 4:2:0 chroma subsampling" << std::endl;
                break;
            case NVJPEG_CSS_411:
                std::cout << "YUV 4:1:1 chroma subsampling" << std::endl;
                break;
            case NVJPEG_CSS_410:
                std::cout << "YUV 4:1:0 chroma subsampling" << std::endl;
                break;
            case NVJPEG_CSS_GRAY:
                std::cout << "Grayscale JPEG " << std::endl;
                break;
            case NVJPEG_CSS_UNKNOWN:
                std::cout << "Unknown chroma subsampling" << std::endl;
        }
    }

    cinfo->output_width = cinfo->widths[0];
    cinfo->output_height = cinfo->heights[0];

    if (cinfo->fmt == NVJPEG_OUTPUT_RGB)
    {
      channels = 3;
      widths[1] = widths[2] = cinfo->widths[0];
      heights[1] = heights[2] = cinfo->heights[0];
    }

    if (cinfo->surf1){
      NvBufSurfaceDestroy (cinfo->surf1);
      cudaCheckError();
      cinfo->surf1 = NULL;
    }
    cparams.gpuId = cinfo->gpu_id;
    cparams.width = cinfo->widths[0];
    cparams.height = cinfo->heights[0];
    cparams.size = 0;
    cparams.colorFormat = NVBUF_COLOR_FORMAT_RGB;
    cparams.layout = NVBUF_LAYOUT_PITCH;
    cparams.memType = NVBUF_MEM_CUDA_DEVICE;
    NvBufSurfaceCreate (&cinfo->surf1, 1, &cparams);

    // realloc output buffer if required
    for (int c = 0; c < channels; c++)
    {
      int mul = 1;
      int aw = mul*widths[c];
      int ah = heights[c];
      int sz = aw*ah;
      cinfo->iout[0].pitch[c] = aw;
      if (sz > cinfo->isz[0].pitch[c])
      {
        cinfo->isz[0].pitch[c] = sz;
      }
    }
#endif

    break;
  case DSTATE_READY:
    /* Can't advance past first SOS until start_decompress is called */
    retcode = JPEG_REACHED_SOS;
    break;
  case DSTATE_PRELOAD:
  case DSTATE_PRESCAN:
  case DSTATE_SCANNING:
  case DSTATE_RAW_OK:
  case DSTATE_BUFIMAGE:
  case DSTATE_BUFPOST:
  case DSTATE_STOPPING:
    retcode = (*cinfo->inputctl->consume_input) (cinfo);
    break;
  default:
    ERREXIT1(cinfo, JERR_BAD_STATE, cinfo->global_state);
  }
  return retcode;
}


/*
 * Have we finished reading the input file?
 */

GLOBAL(boolean)
jpeg_input_complete (j_decompress_ptr cinfo)
{
  /* Check for valid jpeg object */
  if (cinfo->global_state < DSTATE_START ||
      cinfo->global_state > DSTATE_STOPPING)
    ERREXIT1(cinfo, JERR_BAD_STATE, cinfo->global_state);
  return cinfo->inputctl->eoi_reached;
}


/*
 * Is there more than one scan?
 */

GLOBAL(boolean)
jpeg_has_multiple_scans (j_decompress_ptr cinfo)
{
  /* Only valid after jpeg_read_header completes */
  if (cinfo->global_state < DSTATE_READY ||
      cinfo->global_state > DSTATE_STOPPING)
    ERREXIT1(cinfo, JERR_BAD_STATE, cinfo->global_state);
  return cinfo->inputctl->has_multiple_scans;
}


/*
 * Finish JPEG decompression.
 *
 * This will normally just verify the file trailer and release temp storage.
 *
 * Returns FALSE if suspended.  The return value need be inspected only if
 * a suspending data source is used.
 */

GLOBAL(boolean)
jpeg_finish_decompress (j_decompress_ptr cinfo)
{
#ifdef TEGRA_ACCELERATE
    if (cinfo->tegra_acceleration == TRUE)
    {
          /* Clean up the source - skia source will require this */
          (*cinfo->src->term_source) (cinfo);

          /* We can use jpeg_abort to release memory and reset global_state */
          jpeg_abort((j_common_ptr) cinfo);
          return TRUE;
    }
#endif
#ifdef GPU_ACCELERATE
    {
      (*cinfo->src->term_source) (cinfo);

      /* We can use jpeg_abort to release memory and reset global_state */
      jpeg_abort((j_common_ptr) cinfo);
      return TRUE;
    }
#endif

    if ((cinfo->global_state == DSTATE_SCANNING ||
       cinfo->global_state == DSTATE_RAW_OK) && ! cinfo->buffered_image) {
    /* Terminate final pass of non-buffered mode */
    if (cinfo->output_scanline < cinfo->output_height)
      ERREXIT(cinfo, JERR_TOO_LITTLE_DATA);
    (*cinfo->master->finish_output_pass) (cinfo);
    cinfo->global_state = DSTATE_STOPPING;
  } else if (cinfo->global_state == DSTATE_BUFIMAGE) {
    /* Finishing after a buffered-image operation */
    cinfo->global_state = DSTATE_STOPPING;
  } else if (cinfo->global_state != DSTATE_STOPPING) {
    /* STOPPING = repeat call after a suspension, anything else is error */
    ERREXIT1(cinfo, JERR_BAD_STATE, cinfo->global_state);
  }
  /* Read until EOI */
  while (! cinfo->inputctl->eoi_reached) {
    if ((*cinfo->inputctl->consume_input) (cinfo) == JPEG_SUSPENDED)
      return FALSE;		/* Suspend, come back later */
  }
  /* Do final cleanup */
  (*cinfo->src->term_source) (cinfo);
  /* We can use jpeg_abort to release memory and reset global_state */
  jpeg_abort((j_common_ptr) cinfo);
  return TRUE;
}
