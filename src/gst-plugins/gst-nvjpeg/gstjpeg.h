/* GStreamer
 * Copyright (C) <1999> Erik Walthinsen <omega@cse.ogi.edu>
 * SPDX-FileCopyrightText: Copyright (c) 2014-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: LGPL-2.0-or-later
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Library General Public
 * License as published by the Free Software Foundation; either
 * version 2 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Library General Public License for more details.
 *
 * You should have received a copy of the GNU Library General Public
 * License along with this library; if not, write to the
 * Free Software Foundation, Inc., 51 Franklin St, Fifth Floor,
 * Boston, MA 02110-1301, USA.
 */


#ifndef __GST_JPEG_H__
#define __GST_JPEG_H__

#include <glib-object.h>

#ifdef USE_TARGET_GPU
#ifndef PACKAGE
#define PACKAGE "nvjpegdec"
#endif
#ifndef GETTEXT_PACKAGE
#define GETTEXT_PACKAGE "gst-plugins-good"
#endif
#endif

G_BEGIN_DECLS


#define GST_TYPE_NV_IDCT_METHOD (gst_idct_method_get_type())
GType gst_idct_method_get_type (void);


G_END_DECLS

#endif /* __GST_JPEG_H__ */
