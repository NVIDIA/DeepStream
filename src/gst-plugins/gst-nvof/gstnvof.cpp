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

#include <string.h>
#include <string>
#include <sstream>
#include <iostream>
#include <ostream>
#include <fstream>
#include <sys/time.h>
#include <dlfcn.h>
#include <memory>

#include "gstnvdsbufferpool.h"
#include "gstnvof.h"
#include "gstnvdsmeta.h"

#include "nvds_opticalflow_meta.h"
#include "nvbufsurface.h"

#include "nvtx_helper.h"

GST_DEBUG_CATEGORY_STATIC (gst_ds_optical_flow_debug);
#define GST_CAT_DEFAULT gst_ds_optical_flow_debug

static GQuark _dsmeta_quark = 0;

/* Enum to identify properties */
enum
{
    PROP_0,
    PROP_GPU_DEVICE_ID,
    PROP_DUMP_OF_META,
    PROP_PRESET_LEVEL,
    PROP_OUTPUT_COST,
    PROP_GRID_SIZE,
    PROP_POOL_SIZE,
    PROP_NVOF_LIB_VERSION
};

/* Default values for properties */
#define DEFAULT_GPU_ID             0
#define DEFAULT_BLOCK_SIZE_X     4
#define DEFAULT_BLOCK_SIZE_Y     4
#define DEFAULT_POOL_SIZE         7

#if defined(__aarch64__)
static gchar NVOFSDK_VERSION[128] = "1.0.10";
#else
static gchar NVOFSDK_VERSION[128] = "5.0.7";
#endif

#define NVOF_LIBRARY_ORIN "libnvds_opticalflow_orin.so"
#define NVOF_LIBRARY_DGPU "libnvds_opticalflow_dgpu.so"

//#define MEASURE_TIME
#ifdef MEASURE_TIME
#include <sys/time.h>
#include <stdio.h>

#define START_PROFILE \
    { \
  struct timeval t1, t2; \
  double elapsedTime = 0; \
  double totalReadTime = 0; \
  gettimeofday(&t1, NULL);

#define STOP_PROFILE(X) \
    gettimeofday(&t2, NULL); \
    elapsedTime = (t2.tv_sec - t1.tv_sec) * 1000.0;      \
    elapsedTime += (t2.tv_usec - t1.tv_usec) / 1000.0;   \
    totalReadTime += elapsedTime; \
    printf("(%s)  %p : Pts %" GST_TIME_FORMAT " %s ElaspedTime=%f TotalTime=%f ms\n", \
        GST_ELEMENT_NAME(nvof), nvof, GST_TIME_ARGS(GST_BUFFER_PTS(inbuf)), \
        X, elapsedTime, totalReadTime); \
    }

#else
#define START_PROFILE
#define STOP_PROFILE(X)
#endif

/* By default NVIDIA Hardware allocated memory flows through the pipeline. We
 * will be processing on this type of memory only. */
#define GST_CAPS_FEATURE_MEMORY_NVMM "memory:NVMM"
static GstStaticPadTemplate gst_ds_optical_flow_sink_template =
    GST_STATIC_PAD_TEMPLATE("sink",
                            GST_PAD_SINK,
                            GST_PAD_ALWAYS,
                            GST_STATIC_CAPS(GST_VIDEO_CAPS_MAKE_WITH_FEATURES(
                            "memory:NVMM",
                            "{ NV12 }")));

static GstStaticPadTemplate gst_ds_optical_flow_src_template =
    GST_STATIC_PAD_TEMPLATE("src",
                            GST_PAD_SRC,
                            GST_PAD_ALWAYS,
                            GST_STATIC_CAPS(GST_VIDEO_CAPS_MAKE_WITH_FEATURES(
                            "memory:NVMM",
                            "{ NV12 }")));

#define DEFAULT_PRESET_LEVEL NVOF_PRESET_LEVEL_FAST
GType gst_nvof_preset_get_type (void);
GType gst_nvof_preset_get_type (void)
{
  static GType qtype1 = 0;
  if (qtype1 == 0) {
      static const GEnumValue nvof_presets[] = {
        { NVOF_PRESET_LEVEL_FAST, "High performance and low quality", "NV_OF_PERF_LEVEL_FAST"},
        { NVOF_PRESET_LEVEL_MEDIUM, "Low performance and medium quality", "NV_OF_PERF_LEVEL_MEDIUM"},
        { NVOF_PRESET_LEVEL_SLOW, "Lowest performance and best quality", "NV_OF_PERF_LEVEL_SLOW"},
        {0, NULL, NULL}
      };
    qtype1 = g_enum_register_static ("GstNvOFPresetLevel", nvof_presets);
  }
  return qtype1;
}
#define GST_TYPE_NVOF_PRESET (gst_nvof_preset_get_type ())


#define DEFAULT_GRID_SIZE NVOF_GRID_SIZE_4x4
GType gst_nvof_grid_size_get_type (void);
GType gst_nvof_grid_size_get_type (void)
{
  static GType qtype1 = 0;
  if (qtype1 == 0) {
      static const GEnumValue nvof_grid_size[] = {
        { NVOF_GRID_SIZE_4x4, "Optical Flow Grid Size 4x4", "NVOF_GRID_SIZE_4x4"},
        {0, NULL, NULL}
      };
    qtype1 = g_enum_register_static ("GstNvOFGridSize", nvof_grid_size);
  }
  return qtype1;
}
#define GST_TYPE_NVOF_GRID_SIZE (gst_nvof_grid_size_get_type ())

/* Define our element type. Standard GObject/GStreamer boilerplate stuff */
#define gst_ds_optical_flow_parent_class parent_class
G_DEFINE_TYPE (GstNvOpticalFlow, gst_ds_optical_flow, GST_TYPE_BASE_TRANSFORM);

static void gst_ds_optical_flow_set_property (GObject * object, guint prop_id,
    const GValue * value, GParamSpec * pspec);
static void gst_ds_optical_flow_get_property (GObject * object, guint prop_id,
    GValue * value, GParamSpec * pspec);

static gboolean gst_ds_optical_flow_transform_size(GstBaseTransform* btrans,
        GstPadDirection dir, GstCaps *caps, gsize size, GstCaps* othercaps, gsize* othersize);

static gboolean gst_ds_optical_flow_accept_caps (GstBaseTransform * btrans,
    GstPadDirection direction, GstCaps * caps);

static GstCaps* gst_ds_optical_flow_fixate_caps(GstBaseTransform* btrans,
        GstPadDirection direction, GstCaps* caps, GstCaps* othercaps);

static gboolean gst_ds_optical_flow_set_caps (GstBaseTransform * btrans,
    GstCaps * incaps, GstCaps * outcaps);

static GstCaps* gst_ds_optical_flow_transform_caps(GstBaseTransform* btrans, GstPadDirection dir,
    GstCaps* caps, GstCaps* filter);

static gboolean gst_ds_optical_flow_start (GstBaseTransform * btrans);
static gboolean gst_ds_optical_flow_stop (GstBaseTransform * btrans);

void ds_optical_flow_destroy_oflib_ctx (gpointer key, gpointer value, gpointer user_data);

static GstFlowReturn gst_ds_optical_flow_transform_ip(GstBaseTransform* btrans,
    GstBuffer* inbuf);

/* Install properties, set sink and src pad capabilities, override the required
 * functions of the base class, These are common to all instances of the
 * element.
 */
static void
gst_ds_optical_flow_class_init (GstNvOpticalFlowClass * klass)
{
    GObjectClass *gobject_class;
    GstElementClass *gstelement_class;
    GstBaseTransformClass *gstbasetransform_class;
    gobject_class = (GObjectClass *) klass;
    gstelement_class = (GstElementClass *) klass;
    gstbasetransform_class = (GstBaseTransformClass *) klass;

    /* Overide base class functions */
    gobject_class->set_property = GST_DEBUG_FUNCPTR (gst_ds_optical_flow_set_property);
    gobject_class->get_property = GST_DEBUG_FUNCPTR (gst_ds_optical_flow_get_property);

if(0)
{
    gstbasetransform_class->transform_size = GST_DEBUG_FUNCPTR(gst_ds_optical_flow_transform_size);
    gstbasetransform_class->transform_caps = GST_DEBUG_FUNCPTR(gst_ds_optical_flow_transform_caps);
}

    gstbasetransform_class->set_caps = GST_DEBUG_FUNCPTR (gst_ds_optical_flow_set_caps);
    gstbasetransform_class->start = GST_DEBUG_FUNCPTR (gst_ds_optical_flow_start);
    gstbasetransform_class->stop = GST_DEBUG_FUNCPTR (gst_ds_optical_flow_stop);
    gstbasetransform_class->transform_ip = GST_DEBUG_FUNCPTR (gst_ds_optical_flow_transform_ip);
    gstbasetransform_class->fixate_caps = GST_DEBUG_FUNCPTR (gst_ds_optical_flow_fixate_caps);
    gstbasetransform_class->accept_caps = GST_DEBUG_FUNCPTR (gst_ds_optical_flow_accept_caps);

#if 0
    gstbasetransform_class->transform = GST_DEBUG_FUNCPTR (gst_ds_optical_flow_transform);
#endif

    gstbasetransform_class->passthrough_on_same_caps = TRUE;

    /* Install properties */
    g_object_class_install_property (gobject_class, PROP_GPU_DEVICE_ID,
        g_param_spec_uint ("gpu-id",
            "Set GPU Device ID",
            "Set GPU Device ID", 0,
            G_MAXUINT, 0,
            GParamFlags
            (G_PARAM_READWRITE |
                G_PARAM_STATIC_STRINGS | GST_PARAM_MUTABLE_READY)));

    g_object_class_install_property (gobject_class, PROP_PRESET_LEVEL, \
        g_param_spec_enum ("preset-level", "Preset Level", \
          "Type of Preset Levels",                        \
          GST_TYPE_NVOF_PRESET,                                    \
          DEFAULT_PRESET_LEVEL,                                           \
          (GParamFlags)(G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS |    \
          GST_PARAM_MUTABLE_READY)));

    g_object_class_install_property (gobject_class, PROP_OUTPUT_COST, \
        g_param_spec_boolean ("output-cost", "Output Cost", \
          "Enable to generate confidence associated with the flow vectors. Only applicable for dGPU.",                        \
          FALSE, G_PARAM_READWRITE));

    g_object_class_install_property (gobject_class, PROP_GRID_SIZE, \
        g_param_spec_enum ("grid-size", "Grid Size", \
          "Type of Grid Size",                        \
          GST_TYPE_NVOF_GRID_SIZE,                                    \
          DEFAULT_GRID_SIZE,                                           \
          (GParamFlags)(G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS |    \
          GST_PARAM_MUTABLE_READY)));

    g_object_class_install_property (gobject_class, PROP_DUMP_OF_META,
         g_param_spec_boolean ("dump-of-meta", "Dump Optical Flow Meta", "Dump Optical Flow Meta",
             FALSE, G_PARAM_READWRITE));

    g_object_class_install_property (gobject_class, PROP_NVOF_LIB_VERSION,
            g_param_spec_string ("nvof-lib-version", "Optical Flow Library Version",
              "Optical Flow Library Version",
              NULL,
              (GParamFlags) (G_PARAM_READABLE | G_PARAM_STATIC_STRINGS)));

    g_object_class_install_property (gobject_class, PROP_POOL_SIZE,
       g_param_spec_uint ("pool-size",
            "Internal OF Output Buffer Pool Size",
            "Size of optical flow memory pool",
            1, G_MAXUINT, DEFAULT_POOL_SIZE, (GParamFlags)
            (G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS)));

    /* Set sink and src pad capabilities */
    gst_element_class_add_pad_template (gstelement_class,
        gst_static_pad_template_get (&gst_ds_optical_flow_src_template));
    gst_element_class_add_pad_template (gstelement_class,
        gst_static_pad_template_get (&gst_ds_optical_flow_sink_template));

    /* Set metadata describing the element */
    gst_element_class_set_details_simple(gstelement_class,
          "nvof",
          "nvof",
          "Gstreamer NV Optical Flow Plugin",
          "NVIDIA Corporation. Post on Deepstream for Jetson/Tesla forum for any queries "
          "@ https://devtalk.nvidia.com/default/board/209/");
}

static void
gst_ds_optical_flow_init (GstNvOpticalFlow * nvof)
{
    //GstBaseTransform *btrans = GST_BASE_TRANSFORM (nvof);

    /* Initialize all property variables to default values */
    nvof->gpu_id = DEFAULT_GPU_ID;
    nvof->pool_size = DEFAULT_POOL_SIZE;
    nvof->block_size_x = DEFAULT_BLOCK_SIZE_X;
    nvof->block_size_y = DEFAULT_BLOCK_SIZE_Y;

    nvof->dump_of_meta = FALSE;

    /* This quark is required to identify NvDsMeta when iterating through
     * the buffer metadatas */
    if (!_dsmeta_quark)
      _dsmeta_quark = g_quark_from_static_string (NVDS_META_STRING);
}

/* Function called when a property of the element is set. Standard boilerplate.
 */
static void
gst_ds_optical_flow_set_property (GObject * object, guint prop_id,
    const GValue * value, GParamSpec * pspec)
{
    GstNvOpticalFlow *nvof = GST_NV_OPTICAL_FLOW (object);
    switch (prop_id) {
      case PROP_GPU_DEVICE_ID:
        nvof->gpu_id = g_value_get_uint (value);
        break;
      case PROP_PRESET_LEVEL:
        nvof->preset_level = g_value_get_enum (value);
        break;
      case PROP_OUTPUT_COST:
        nvof->output_cost = g_value_get_boolean (value);
        break;
      case PROP_POOL_SIZE:
        nvof->pool_size = g_value_get_uint (value);
        break;
      case PROP_DUMP_OF_META:
        nvof->dump_of_meta = g_value_get_boolean (value);
        break;
      case PROP_GRID_SIZE:
          nvof->grid_size = g_value_get_enum (value);
          switch (nvof->grid_size)
          {
          case 0:
          default:
              nvof->block_size_x = 4;
              nvof->block_size_y = 4;
              break;
          }
        break;
      default:
        G_OBJECT_WARN_INVALID_PROPERTY_ID (object, prop_id, pspec);
        break;
    }
}

/* Function called when a property of the element is requested. Standard
 * boilerplate.
 */
static void
gst_ds_optical_flow_get_property (GObject * object, guint prop_id,
    GValue * value, GParamSpec * pspec)
{
    GstNvOpticalFlow *nvof = GST_NV_OPTICAL_FLOW (object);
    switch (prop_id) {
      case PROP_GPU_DEVICE_ID:
        g_value_set_uint (value, nvof->gpu_id);
        break;
      case PROP_POOL_SIZE:
        g_value_set_uint (value, nvof->pool_size);
        break;
      case PROP_PRESET_LEVEL:
        g_value_set_enum (value, nvof->preset_level);
        break;
      case PROP_OUTPUT_COST:
        g_value_set_boolean (value, nvof->output_cost);
        break;
      case PROP_DUMP_OF_META:
         g_value_set_boolean (value, nvof->dump_of_meta);
         break;
      case PROP_NVOF_LIB_VERSION:
        g_value_set_static_string (value, NVOFSDK_VERSION);
        break;
      case PROP_GRID_SIZE:
        g_value_set_enum (value, nvof->grid_size);
        break;
      default:
        G_OBJECT_WARN_INVALID_PROPERTY_ID (object, prop_id, pspec);
        break;
    }
}

/**
 * Initialize all resources and start the output thread
 */
static gboolean
gst_ds_optical_flow_start(GstBaseTransform *btrans)
{
  GstNvOpticalFlow *nvof = GST_NV_OPTICAL_FLOW(btrans);
  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, nvof->gpu_id);

  int is_nvgpu = 0;
  NvBufSurfaceDeviceInfo dev_info{};
  if (NvBufSurfaceGetDeviceInfo (&dev_info) == 0) {
    if (dev_info.driverType == NVBUF_DRIVER_TYPE_NVGPU) {
      is_nvgpu = 1;
    }
  }
  printf("Device Number: %d\n", nvof->gpu_id);
  printf("Device name: %s\n", prop.name);
  printf("Device Version %d.%d\n", prop.major, prop.minor);

  //Checking if iGPU or dGPU
  if(is_nvgpu) {
  // Xavier+ SoCs
    if (10*prop.major + prop.minor>=72) {
        printf("  Device Supports Optical Flow Functionality\n\n");
    }
    else {
        printf("ERROR : Device Does NOT Support Optical Flow Functionality\n\n");
        exit (-1);
        return FALSE;
    }
  }
  else {
  // Turing+ SoCs
    if (10*prop.major + prop.minor>=75) {
        printf("  Device Supports Optical Flow Functionality\n\n");
    }
    else {
        printf("ERROR : Device Does NOT Support Optical Flow Functionality\n\n");
        exit (-1);
        return FALSE;
    }
  }

  nvof->of_lib_handle = new std::shared_ptr<OfLibHandle>();
  *nvof->of_lib_handle = std::make_shared<OfLibHandle>(prop.name, is_nvgpu, GST_ELEMENT(nvof));

  if(!(*nvof->of_lib_handle)->nvof_lib) {
    printf("ERROR : nvoflib not loaded and no symbols found\n\n");
    exit (-1);
    return FALSE;
  }


  if (!nvof->of_ctx_umap)
  {
    nvof->of_ctx_umap = new std::unordered_map<guint, std::shared_ptr<OfLibctx>>();
  }

  nvof->pad_index_umap=new std::unordered_map<int, int>();

  return TRUE;
}

void ds_optical_flow_destroy_oflib_ctx (gpointer key, gpointer value, gpointer user_data)
{

  std::shared_ptr<OfLibctx> *ctx = ( std::shared_ptr<OfLibctx> *) value;
  g_print ("%s: Destroying oflib ctx %p\n", __func__, ctx);
  delete ctx;
  //gint source_id = (gint *) key;

}

/**
 * Stop the output thread and free up all the resources
 */
static gboolean
gst_ds_optical_flow_stop (GstBaseTransform * btrans)
{
    GstNvOpticalFlow *nvof = GST_NV_OPTICAL_FLOW (btrans);

    // Deinit the algorithm library
    delete nvof->of_ctx_umap;
    delete nvof->of_lib_handle;

    delete nvof->pad_index_umap;

    GST_DEBUG_OBJECT (nvof, "ctx lib released \n");

    return TRUE;
}

static gboolean
gst_ds_optical_flow_transform_size(GstBaseTransform* btrans,
        GstPadDirection dir, GstCaps *caps, gsize size, GstCaps* othercaps, gsize* othersize)
{
    gboolean ret = TRUE;
    GstVideoInfo info = {0};

    ret = gst_video_info_from_caps(&info, othercaps);
    if (ret) *othersize = info.size;

    return ret;
}

static gboolean
gst_ds_optical_flow_accept_caps (GstBaseTransform * btrans,
    GstPadDirection direction, GstCaps * caps)
{
    GstNvOpticalFlow* nvof = GST_NV_OPTICAL_FLOW(btrans);
    GST_INFO_OBJECT (nvof, "\n%s : ACCEPT CAPS = %" GST_PTR_FORMAT "\n\n", __func__, caps);
    return TRUE;
}

/* fixate the caps on the other side */
static GstCaps* gst_ds_optical_flow_fixate_caps(GstBaseTransform* btrans,
        GstPadDirection direction, GstCaps* caps, GstCaps* othercaps)
{
    GstNvOpticalFlow* nvof = GST_NV_OPTICAL_FLOW(btrans);
    GstStructure *s1, *s2;
    GstCaps* result;
    gint num, denom;

    othercaps = gst_caps_truncate(othercaps);
    othercaps = gst_caps_make_writable(othercaps);
    s2 = gst_caps_get_structure(othercaps, 0);

    GST_INFO_OBJECT (nvof, "\n %s : direction %d \n", __func__, direction);
    GST_INFO_OBJECT (nvof, "\n%s : CAPS = %" GST_PTR_FORMAT "\n\n", __func__, caps);
    GST_INFO_OBJECT (nvof, "%s : OTHER CAPS = %" GST_PTR_FORMAT "\n\n", __func__, othercaps);

    // Set the grid-size new caps property for nvofvisual component
    {
        GValue block_x_value = {0};
        GValue block_y_value = {0};
        g_value_init (&block_x_value, G_TYPE_INT);
        g_value_init (&block_y_value, G_TYPE_INT);

        g_value_set_int (&block_x_value, nvof->block_size_x);
        g_value_set_int (&block_y_value, nvof->block_size_y);

      caps = gst_caps_copy(caps);

        s1 = gst_caps_get_structure(caps, 0);
        gst_structure_set_value (s1, "of-block-size-x", &block_x_value);
        gst_structure_set_value (s1, "of-block-size-y", &block_y_value);
        g_value_unset (&block_x_value);
        g_value_unset (&block_y_value);

        GST_INFO_OBJECT (nvof, "\n%s : NEW CAPS = %" GST_PTR_FORMAT "\n\n", __func__, caps);
    }
    /* wanna trigger transform_ip_passthrough when it is necessary, say the other pad
       is using the same format. However I can't find the right API to do the judge and
       has to intersect it */
    if (gst_caps_can_intersect(othercaps, caps))
    {
        /* the makes the caps on the other side identical to that on this pad, thus
           will do passthrough since we've already set passthrough_on_same_caps */
        result = gst_caps_copy(caps);
    }
    else
    {
        /* otherwise the dimension of the output heatmap needs to be fixated */
        gst_structure_fixate_field_nearest_int(s2, "width", nvof->processing_width);
        gst_structure_fixate_field_nearest_int(s2, "height", nvof->processing_height);
        s1 = gst_caps_get_structure(caps, 0);
        if (gst_structure_get_fraction(s1, "framerate", &num, &denom))
        {
            gst_structure_fixate_field_nearest_fraction(s2, "framerate", num, denom);
        }
        result = gst_caps_ref(othercaps);
    }

    gst_caps_unref(othercaps);
    gst_caps_unref(caps);
    GST_INFO_OBJECT(nvof, "CAPS fixate: %" GST_PTR_FORMAT ", direction %d",
                    result, direction);
    return result;
}

/**
 * Called when source / sink pad capabilities have been negotiated.
 */
static gboolean
gst_ds_optical_flow_set_caps (GstBaseTransform * btrans, GstCaps * incaps,
    GstCaps * outcaps)
{
    GstNvOpticalFlow *nvof = GST_NV_OPTICAL_FLOW (btrans);


    GST_INFO_OBJECT (nvof, "\n%s : IN CAPS = %" GST_PTR_FORMAT "\n\n", __func__, incaps);
    GST_INFO_OBJECT (nvof, "\n%s : OUT CAPS = %" GST_PTR_FORMAT "\n\n", __func__, outcaps);

    /* Save the input video information, since this will be required later. */
    gst_video_info_from_caps(&nvof->video_info, incaps);

    nvof->processing_width = nvof->video_info.width;
    nvof->processing_height = nvof->video_info.height;

    GstStructure *s1 = gst_caps_get_structure(incaps, 0);
    gst_structure_get_int (s1, "batch-size", &nvof->batch_size);

    if (nvof->batch_size == 0)
    {
        g_print ("nvopticalflow: Received invalid batch_size i.e. 0\n");
        return FALSE;
    }

#if 1
    gint i = 0;
    // Move this inside the dgpu library
    if (cudaSetDevice(nvof->gpu_id) != cudaSuccess)
    {
        g_printerr("Error: failed to set GPU to %d\n", nvof->gpu_id);
        return GST_FLOW_ERROR;
    }

    for (i=0; i < nvof->batch_size; i++)
    {
        guint pad_index = i;

        auto ofctx_at_indx = (*nvof->of_ctx_umap)[pad_index];
        if (!ofctx_at_indx)
        {
            g_print ("%s: Creating OpticalFlow Context for Source = %d\n", __func__, pad_index);

            NvOpticalFlowCtx *ofctx_created = (*nvof->of_lib_handle)->funcDsOFCreate();

            if (!ofctx_created)
            {
                g_print ("%s: Failed while creating OpticalFlow Context for Source = %d\n", __func__, pad_index);
                return GST_FLOW_ERROR;
            }

            NvOpticalFlowInitParams init_params =
            {
                    nvof->processing_width,
                    nvof->processing_height,
                    nvof->pool_size,
                    nvof->gpu_id,
                    (bool) nvof->output_cost,
                    (NvOpticalFlowPresetLevel) nvof->preset_level,
                    (NvOpticalFlowGridSize) nvof->grid_size
            };

            if (!(*nvof->of_lib_handle)->funcDsOFCtxInit(ofctx_created, &init_params))
            {
                GST_WARNING_OBJECT(nvof, "Failed to create OpticalFlow context");
                return GST_FLOW_ERROR;
            }

            (*nvof->of_ctx_umap)[pad_index] = std::make_shared<OfLibctx>(ofctx_created,(*nvof->of_lib_handle) );
        }
    }
#endif

    return TRUE;
}

static GstCaps*
gst_ds_optical_flow_transform_caps(GstBaseTransform* btrans, GstPadDirection dir,
    GstCaps* caps, GstCaps* filter)
{
    GstCaps* othercaps = NULL;
    GstCaps* tmpl = NULL;

    /* caps of the other side is tied to its template regardless of given caps on
       this pad */
    if (dir == GST_PAD_SINK)
    {
        tmpl = gst_pad_get_pad_template_caps(btrans->srcpad);
    }
    else
    {
        tmpl = gst_pad_get_pad_template_caps(btrans->sinkpad);
    }

    if (filter)
    {
        othercaps = gst_caps_intersect_full(filter, tmpl, GST_CAPS_INTERSECT_FIRST);
    }
    else
    {
        othercaps = gst_caps_ref(tmpl);
    }

    gst_caps_unref(tmpl);

    return othercaps;
}


static gpointer copy_nvof_ds_meta (gpointer data, gpointer user_data)
{
    NvDsUserMeta *user_meta = (NvDsUserMeta *)data;
    cudaError_t result;

    if (user_meta)
    {
        NvDsOpticalFlowMeta *src_of_meta = (NvDsOpticalFlowMeta *) user_meta->user_meta_data;
        NvDsOpticalFlowMeta *dst_of_meta = (NvDsOpticalFlowMeta *) calloc (1, sizeof (NvDsOpticalFlowMeta));
        guint size = src_of_meta->rows * src_of_meta->cols * src_of_meta->mv_size;

        memcpy(dst_of_meta, src_of_meta, sizeof (NvDsOpticalFlowMeta));

        result = cudaMallocHost (&dst_of_meta->data, size);
        if (cudaSuccess != result)
        {
            fprintf(stderr, "Could not allocate cuda host buffer");
            exit(-1);
        }

        memcpy(dst_of_meta->data, src_of_meta->data, size);

        if (src_of_meta->cost) {
          size = src_of_meta->rows * src_of_meta->cols * src_of_meta->cost_size;
          result = cudaMallocHost (&dst_of_meta->cost, size);
          if (cudaSuccess != result)
          {
              fprintf(stderr, "Could not allocate cuda host buffer");
              exit(-1);
          }

          memcpy(dst_of_meta->cost, src_of_meta->cost, size);
        }

        // Mark priv as NULL in case of transform case
        dst_of_meta->priv = NULL;
        return (gpointer)dst_of_meta;
    }
    return NULL;
}

OfLibHandle::OfLibHandle(char *name, gint integrated, GstElement *nvof)
{
    if(integrated)
    {
      if(strcmp(name,"Orin")==0)
      {
        nvof_lib = dlopen (NVOF_LIBRARY_ORIN, RTLD_NOW | RTLD_NODELETE);
      }
      else
      {
        g_print ("%s: Support is deprecated\n", GST_ELEMENT_NAME(nvof));
        return;
      }
    }
    else {
        nvof_lib = dlopen (NVOF_LIBRARY_DGPU, RTLD_NOW | RTLD_NODELETE);
    }

  if (nvof_lib)
  {
    funcDsOFCreate = (fnpDsOFCreate) dlsym (nvof_lib, "NvOpticalFlowCreate");
    funcDsOFCtxInit = (fnpDsOFCtxInit) dlsym (nvof_lib, "NvOpticalFlowCtxInit");
    funcDsOFExecuteAsync = (fnpDsOFExecuteAsync) dlsym (nvof_lib, "NvOpticalFlowExecuteAsync");
    funcDsOFSynchronize = (fnpDsOFSynchronize) dlsym (nvof_lib, "NvOpticalFlowSynchonize");
    funcDsOFFreeData = (fnpDsOFFreeData) dlsym (nvof_lib, "NvOpticalFlowFreeData");
    funcDsOFCtxDestroy = (fnpDsOFCtxDestroy) dlsym (nvof_lib, "NvOpticalFlowCtxDestroy");
  }
  else
  {
    if(integrated) {
      g_print ("%s: Error opening library %s Error %s\n", GST_ELEMENT_NAME(nvof), NVOF_LIBRARY_ORIN, dlerror());
    }
    else {
      g_print ("%s: Error opening library %s Error %s\n", GST_ELEMENT_NAME(nvof), NVOF_LIBRARY_DGPU, dlerror());
    }
    return ;
  }

  if (nvof_lib &&
      (!funcDsOFCreate ||
      !funcDsOFCtxInit ||
      !funcDsOFExecuteAsync ||
      !funcDsOFSynchronize ||
      !funcDsOFFreeData ||
      !funcDsOFCtxDestroy))
  {
    dlclose (nvof_lib);
    nvof_lib = NULL;
    funcDsOFCreate = NULL;
    funcDsOFCtxInit = NULL;
    funcDsOFExecuteAsync = NULL;
    funcDsOFSynchronize = NULL;
    funcDsOFFreeData = NULL;
    funcDsOFCtxDestroy = NULL;
  }

}

OfLibHandle::~OfLibHandle()
{
    if (nvof_lib){
        dlclose (nvof_lib);
    }
}

/**
 * Free the metadata allocated in attach_metadata_full_frame
 */
static void
free_nvof_ds_meta (gpointer meta_data, gpointer user_data)
{
  NvDsUserMeta *user_meta = (NvDsUserMeta *) meta_data;
  // TODO: FIX TO BE ADDED, getting called two times from meta lib
  if (user_meta && user_meta->user_meta_data)
  {
    NvDsOpticalFlowMeta *ofmeta = (NvDsOpticalFlowMeta *) user_meta->user_meta_data;
    if (ofmeta->priv )
    {
        auto ofctx = (std::shared_ptr<OfLibctx> *) ofmeta->priv;
        (*ofctx)->of_lib_ctx_handle->funcDsOFFreeData ((NvOpticalFlowCtx *) (*ofctx)->ofctx , ofmeta->data, ofmeta->cost);

        delete ofctx;
    }
    else
    {
        // Transform case
        cudaFreeHost (ofmeta->data);
        if (ofmeta->cost) cudaFreeHost (ofmeta->cost);
    }
    free (ofmeta);
    user_meta->user_meta_data = NULL;
  }
}

static GstFlowReturn
gst_ds_optical_flow_transform_ip (GstBaseTransform *btrans, GstBuffer *inbuf)
{
    GstNvOpticalFlow *nvof = GST_NV_OPTICAL_FLOW (btrans);
    GstMapInfo in_map_info;
    NvBufSurface *surface = NULL;
    NvDsOpticalFlowMeta *ofmeta = NULL;
    GstMeta *gst_meta = NULL;
    NvDsMeta *dsmeta = NULL;
    NvDsBatchMeta *batch_meta = NULL;
    gpointer state = NULL;
    guint i = 0;

    START_PROFILE;

    nvof->frame_num++;

    char context_name[100];
    snprintf(context_name, sizeof(context_name), "%s_(Frame=%" G_GUINT64_FORMAT ")",
        GST_ELEMENT_NAME(nvof), nvof->frame_num);
    nvtx_helper_push_pop(context_name);

    nvds_set_input_system_timestamp (inbuf, GST_ELEMENT_NAME (nvof));
    memset (&in_map_info, 0, sizeof (in_map_info));

    while ((gst_meta = gst_buffer_iterate_meta (inbuf, &state)))
    {
      if (gst_meta_api_type_has_tag(gst_meta->info->api, _dsmeta_quark))
      {
        dsmeta = (NvDsMeta *) gst_meta;
        if (dsmeta->meta_type == NVDS_BATCH_GST_META) {
          batch_meta = (NvDsBatchMeta *)dsmeta->meta_data;
          break;
        }
      }
    }

    if (batch_meta == NULL)
    {
        g_print ("batch_meta not found, skipping optical flow execution\n");
        return GST_FLOW_ERROR;
    }

    if (!gst_buffer_map (inbuf, &in_map_info, GST_MAP_READ))
    {
        g_print ("Error: Failed to map gst buffer\n");
        return GST_FLOW_ERROR;
    }
    surface = (NvBufSurface *) in_map_info.data;
    gst_buffer_unmap (inbuf, &in_map_info);

    // Move this inside the dgpu library
    if (cudaSetDevice(nvof->gpu_id) != cudaSuccess)
    {
        g_printerr("Error: failed to set GPU to %d\n", nvof->gpu_id);
        return GST_FLOW_ERROR;
    }

    GST_DEBUG_OBJECT (nvof, "processing %" GST_PTR_FORMAT ", Frame %" G_GUINT64_FORMAT " Surface %p",
            inbuf, nvof->frame_num, surface);

    // TODO:
    // for each buffer in batch, call OF execution
    for (i=0; i < batch_meta->num_frames_in_batch; i++)
    {
        NvOpticalFlowOutput* output = (NvOpticalFlowOutput*)g_malloc0(sizeof(NvOpticalFlowOutput));
        NvDsFrameMeta *frame_meta = nvds_get_nth_frame_meta (batch_meta->frame_meta_list, i);
        guint pad_index = frame_meta->pad_index;

        if (nvof->pad_index_umap->find(pad_index) != nvof->pad_index_umap->end()) {
            g_print ("Error: A batch of multiple frames received from the same source.\n");
            g_print ("Set sync-inputs property of streammux to TRUE.\n");
            g_free(output);
            return GST_FLOW_ERROR;
        }

        nvof->pad_index_umap->insert({pad_index, nvof->frame_num});

        auto ofctx_at_indx = (*nvof->of_ctx_umap)[pad_index];
        if (!ofctx_at_indx)
        {
            g_print ("%s: Creating OpticalFlow Context for Source = %d\n", __func__, pad_index);
            NvOpticalFlowCtx *ofctx_created = (*nvof->of_lib_handle)->funcDsOFCreate();

            if (ofctx_created == NULL)
            {
                g_print ("%s: Failed while creating OpticalFlow Context for Source = %d\n", __func__, pad_index);
                g_free(output);
                return GST_FLOW_ERROR;
            }

            NvOpticalFlowInitParams init_params =
            {
                    surface->surfaceList[i].width,
                    surface->surfaceList[i].height,
                    nvof->pool_size,
                    nvof->gpu_id,
                    (bool) nvof->output_cost,
                    (NvOpticalFlowPresetLevel) nvof->preset_level,
                    (NvOpticalFlowGridSize) nvof->grid_size
            };

            if (!(*nvof->of_lib_handle)->funcDsOFCtxInit(ofctx_created, &init_params))
            {
                GST_WARNING_OBJECT(nvof, "Failed to create OpticalFlow context");
                return GST_FLOW_ERROR;
            }

            ofctx_at_indx = (*nvof->of_ctx_umap)[pad_index] = std::make_shared<OfLibctx>(ofctx_created,(*nvof->of_lib_handle) );
        }

        output->data = NULL;

#if 0
        if (CHECK_NVDS_MEMORY_AND_GPUID (nvof, surface))
            break;
#endif

        // Process to get the output if optical flow is generated correctly
        if (!(*nvof->of_lib_handle)->funcDsOFExecuteAsync (ofctx_at_indx->ofctx, (void*)&surface->surfaceList[i],
                                surface->surfaceList[i].width,
                                surface->surfaceList[i].height,
                                output) && output->data != NULL)
        {
                g_free(output);
            GST_ERROR_OBJECT(nvof, "Error : Optical Flow Failed in function ExecuteAsync");
            return GST_FLOW_ERROR;
        }
    }

    nvof->pad_index_umap->clear();
    for (i=0; i < batch_meta->num_frames_in_batch; i++)
    {
        NvDsFrameMeta *frame_meta = nvds_get_nth_frame_meta (batch_meta->frame_meta_list, i);
        guint pad_index = frame_meta->pad_index;

        auto ofctx_at_indx = (*nvof->of_ctx_umap)[pad_index];

        NvOpticalFlowOutput *output = (*nvof->of_lib_handle)->funcDsOFSynchronize (ofctx_at_indx->ofctx);

        if (output == NULL)
            continue;

        auto ofctx_priv = new std::shared_ptr<OfLibctx>;
        *ofctx_priv =  ofctx_at_indx;

        ofmeta = (NvDsOpticalFlowMeta *)g_malloc0(sizeof(NvDsOpticalFlowMeta));
        ofmeta->frame_num = nvof->frame_num;
        ofmeta->cols = output->cols;
        ofmeta->rows = output->rows;
        ofmeta->data = output->data;
        ofmeta->mv_size = output->elemSize;
        ofmeta->cost = output->cost;
        ofmeta->cost_size = output->costSize;
        ofmeta->reserved = (GstElement *)nvof;
        ofmeta->priv = ofctx_priv;

        g_free(output);

        //gst_object_ref(ofmeta->reserved);

        // Attach - Optical Flow MetaData
        NvDsUserMeta *user_meta = nvds_acquire_user_meta_from_pool (batch_meta);

        user_meta->user_meta_data = ofmeta;
        user_meta->base_meta.meta_type = (NvDsMetaType) NVDS_OPTICAL_FLOW_META;
        user_meta->base_meta.copy_func = copy_nvof_ds_meta;
        user_meta->base_meta.release_func = free_nvof_ds_meta;

        nvds_add_user_meta_to_frame (frame_meta, user_meta);

        if (nvof->dump_of_meta)
        {
          std::ofstream outfile;
          guint size = ofmeta->cols * ofmeta->rows * ofmeta->mv_size;
          char str[7];
          snprintf (str, 7, "%04ld", nvof->frame_num);

            std::string tmp = "_" + std::to_string(surface->surfaceList[i].width)
              + "x" + std::to_string(surface->surfaceList[i].height) + "_" +
              "BS-" + std::to_string(pad_index) +
              "-FR-" + str;

            std::string fname = GST_ELEMENT_NAME(nvof) + tmp + ".mv";

          outfile.open (fname, std::ofstream::out);
          outfile.write(reinterpret_cast<char*>(ofmeta->data), size);
          outfile.close();

          if (ofmeta->cost) {
            std::string fname = GST_ELEMENT_NAME(nvof) + tmp + "_cost.txt";
            std::ofstream costfile(fname);

            for (guint i = 0; i < ofmeta->cols * ofmeta->rows; i++) {
              uint8_t *ptr = (uint8_t *) ofmeta->cost + i*sizeof(uint8_t);
              int num = *ptr;
              costfile << num << " ";
            }
            costfile.close();
          }
        }
    }

    nvds_set_output_system_timestamp (inbuf, GST_ELEMENT_NAME (nvof));
    nvtx_helper_push_pop(NULL);

    STOP_PROFILE("\t********* OpticalFlow Done *********");
    return GST_FLOW_OK;
}

/**
 * Boiler plate for registering a plugin and an element.
 */
static gboolean
ds_optical_flow_plugin_init (GstPlugin * plugin)
{
    GST_DEBUG_CATEGORY_INIT (gst_ds_optical_flow_debug, "nvof", 0,
      "nvof plugin");

    return gst_element_register (plugin, "nvof", GST_RANK_PRIMARY,
          GST_TYPE_NV_OPTICAL_FLOW);
}

GST_PLUGIN_DEFINE (GST_VERSION_MAJOR,
    GST_VERSION_MINOR,
    nvdsgst_of,
    DESCRIPTION, ds_optical_flow_plugin_init, "4.0", LICENSE, BINARY_PACKAGE, URL)
