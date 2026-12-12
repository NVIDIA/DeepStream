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

/*
 * GstVideoSEIMeta: carries a user SEI payload on a GstBuffer.
 *
 * The decoder (nvv4l2decoder) attaches the parsed SEI payload, nvstreammux and
 * libnvds_sei_serialization read it, and the encoder (nvv4l2h264enc/h265enc)
 * writes it back into the bitstream.
 *
 * Ownership: the meta owns sei_metadata_ptr. It must be allocated with
 * g_malloc()/malloc() and is released with g_free() when the meta is freed.
 * Copying the buffer deep-copies the payload.
 *
 * ABI: this file is compiled as C++. The header gives the two GType/info
 * getters C symbol names (asm labels); gst_buffer_add_video_sei_meta() and
 * gst_buffer_get_video_sei_meta() keep C++ linkage, as in earlier releases.
 */

#include <string.h>

#include "gstnvdsseimeta.h"

#define SEI_META_API_NAME "GstVideoSEIMetaAPI"
#define SEI_META_IMPL_NAME "GstVideoSEIMeta"

static gboolean
gst_video_sei_meta_init (GstMeta *meta, gpointer params, GstBuffer *buffer)
{
  GstVideoSEIMeta *sei_meta = (GstVideoSEIMeta *) meta;

  (void) params;
  (void) buffer;
  sei_meta->sei_metadata_size = 0;
  sei_meta->sei_metadata_ptr = NULL;
  return TRUE;
}

static void
gst_video_sei_meta_free (GstMeta *meta, GstBuffer *buffer)
{
  GstVideoSEIMeta *sei_meta = (GstVideoSEIMeta *) meta;

  (void) buffer;
  if (sei_meta && sei_meta->sei_metadata_ptr) {
    g_free (sei_meta->sei_metadata_ptr);
    sei_meta->sei_metadata_ptr = NULL;
  }
}

/* Every transform copies the payload, so the SEI data follows the buffer
 * through copies, conversions and scaling. */
static gboolean
gst_video_sei_meta_transform (GstBuffer *dest, GstMeta *meta,
    GstBuffer *buffer, GQuark type, gpointer data)
{
  GstVideoSEIMeta *src = (GstVideoSEIMeta *) meta;
  GstVideoSEIMeta *dst;

  (void) buffer;
  (void) type;
  (void) data;

  dst = (GstVideoSEIMeta *) gst_buffer_add_meta (dest,
      GST_VIDEO_SEI_META_INFO, NULL);
  if (!dst)
    return FALSE;

  dst->sei_metadata_type = GST_USER_SEI_META;
  dst->sei_metadata_size = src->sei_metadata_size;
  dst->sei_metadata_ptr = g_malloc0 (src->sei_metadata_size);
  if (src->sei_metadata_ptr && src->sei_metadata_size)
    memcpy (dst->sei_metadata_ptr, src->sei_metadata_ptr,
        src->sei_metadata_size);
  return TRUE;
}

GType
gst_video_sei_meta_api_get_type (void)
{
  static gsize type = 0;

  if (g_once_init_enter (&type)) {
    static const gchar *tags[] = { "nvdssei", NULL };
    /* Another copy of this library (for example one in the Jetson BSP) may
     * already have registered the API in this process; reuse it. */
    GType api = g_type_from_name (SEI_META_API_NAME);

    if (api == 0)
      api = gst_meta_api_type_register (SEI_META_API_NAME, tags);
    g_once_init_leave (&type, api);
  }
  return (GType) type;
}

const GstMetaInfo *
gst_video_sei_meta_get_info (void)
{
  static const GstMetaInfo *info = NULL;

  if (g_once_init_enter ((gsize *) &info)) {
    const GstMetaInfo *mi = gst_meta_get_info (SEI_META_IMPL_NAME);

    if (!mi)
      mi = gst_meta_register (GST_VIDEO_SEI_META_API_TYPE, SEI_META_IMPL_NAME,
          sizeof (GstVideoSEIMeta), gst_video_sei_meta_init,
          gst_video_sei_meta_free, gst_video_sei_meta_transform);
    g_once_init_leave ((gsize *) &info, (gsize) mi);
  }
  return info;
}

/* Adds the meta even when the buffer is shared (refcount > 1), as earlier
 * releases did: marking the buffer LOCKABLE for the call makes
 * gst_buffer_add_meta() check the lock state instead of the refcount. */
GstVideoSEIMeta *
gst_buffer_add_video_sei_meta (GstBuffer *buffer)
{
  GstVideoSEIMeta *meta;
  gboolean was_lockable;

  g_return_val_if_fail (GST_IS_BUFFER (buffer), NULL);

  was_lockable =
      GST_MINI_OBJECT_FLAG_IS_SET (buffer, GST_MINI_OBJECT_FLAG_LOCKABLE);
  GST_MINI_OBJECT_FLAG_SET (buffer, GST_MINI_OBJECT_FLAG_LOCKABLE);
  meta = (GstVideoSEIMeta *) gst_buffer_add_meta (buffer,
      GST_VIDEO_SEI_META_INFO, NULL);
  if (!was_lockable)
    GST_MINI_OBJECT_FLAG_UNSET (buffer, GST_MINI_OBJECT_FLAG_LOCKABLE);
  return meta;
}

GstVideoSEIMeta *
gst_buffer_get_video_sei_meta (GstBuffer *buffer)
{
  g_return_val_if_fail (GST_IS_BUFFER (buffer), NULL);

  return (GstVideoSEIMeta *) gst_buffer_get_meta (buffer,
      GST_VIDEO_SEI_META_API_TYPE);
}
