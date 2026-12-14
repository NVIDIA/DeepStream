/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
  static gsize info = 0;

  if (g_once_init_enter (&info)) {
    const GstMetaInfo *mi = gst_meta_get_info (SEI_META_IMPL_NAME);

    if (!mi)
      mi = gst_meta_register (GST_VIDEO_SEI_META_API_TYPE, SEI_META_IMPL_NAME,
          sizeof (GstVideoSEIMeta), gst_video_sei_meta_init,
          gst_video_sei_meta_free, gst_video_sei_meta_transform);
    g_once_init_leave (&info, (gsize) mi);
  }
  return (const GstMetaInfo *) info;
}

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
