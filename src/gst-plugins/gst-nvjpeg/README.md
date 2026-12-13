<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# gst-nvjpeg

Source for `libnvdsgst_jpeg.so`, which provides the `nvjpegenc` and
`nvjpegdec` elements: GPU-accelerated JPEG encode and decode for NVMM
(`NvBufSurface`) buffers. It is a fork of the GStreamer `gst-plugins-good`
jpeg plugin and uses `libnvds_lljpeg.so` from
[`src/utils/nvds_lljpeg`](../../utils/nvds_lljpeg/) as its JPEG backend.

dGPU only. On Jetson the Makefile does nothing; Jetson uses the L4T JPEG plugin.

## Build

Built by `bash build/build.sh` in the `gst-plugins` stage. `libnvds_lljpeg.so`
must already be installed (the `utils` stage does this). To build alone:

```bash
make CUDA_VER=13.5
make CUDA_VER=13.5 install   # copies the plugin to <deepstream>/lib/gst-plugins/
```

Headers come from `LLJPEG_DIR` (default `../../utils/nvds_lljpeg`). The
library is linked from `LLJPEG_LIB_DIR` (default `LIB_INSTALL_DIR`,
`/opt/nvidia/deepstream/deepstream-9.3/lib/`). Also links the BSP library
`libnvbufsurface.so`.

## License

GNU Library General Public License version 2 or later (SPDX tag
`LGPL-2.0-or-later`, matching the license notice in each header); see [LICENSE.libgstnvjpeg](LICENSE.libgstnvjpeg). [COPYING](COPYING)
is the upstream `gst-plugins-good` license text (LGPL-2.1). Each source file keeps its
upstream GStreamer notices (Erik Walthinsen, Tim-Philipp Müller,
Collabora Ltd.) alongside the NVIDIA notice. `gst/gst-i18n-plugin.h` is from
GStreamer (LGPL-2.0-or-later). The NVIDIA-authored `Makefile` and this README
are Apache-2.0. Do not replace the per-file headers.
