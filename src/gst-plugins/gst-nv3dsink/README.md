<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# gst-nv3dsink

Source for `libgstnvvideosinks.so`, which provides the `nv3dsink` element: an
EGL/GLES video sink that renders NVMM (`NvBufSurface`) frames through X11.

## Build

Built by `bash build/build.sh` in the `gst-plugins` stage on x86 and SBSA.
On Jetson the stage skips it because the L4T BSP already provides `nv3dsink`.
To build alone:

```bash
make CUDA_VER=13.5
make CUDA_VER=13.5 install   # copies the plugin to <deepstream>/lib/gst-plugins/
```

Requires GStreamer, GLESv2, EGL and X11 development packages and the CUDA
toolkit. Links the BSP library `libnvbufsurface.so` from `LIB_INSTALL_DIR`
(default `/opt/nvidia/deepstream/deepstream-9.3/lib/`).

## License

LGPL-2.1-only; see [LICENSE.libgstnvvideosinks](LICENSE.libgstnvvideosinks).
`common/renderer/renderer_gl.c` is derived from GStreamer `gst-plugins-bad`
and keeps its Collabora notice. The NVIDIA-authored `common/x11/window_x11.*`,
`Makefile` and this README are Apache-2.0. Do not replace the per-file headers.
