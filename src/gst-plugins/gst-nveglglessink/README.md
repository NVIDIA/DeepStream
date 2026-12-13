<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# gst-nveglglessink

Source for `libnvdsgst_eglglessink.so`, which provides the `nveglglessink`
element: an EGL/GLES video sink for NVMM (`NvBufSurface`) frames. It is a fork
of the `gst-plugins-bad` eglglessink.

## Build

Built by `bash build/build.sh` in the `gst-plugins` stage on x86 and SBSA.
On Jetson the stage skips it because the L4T BSP already provides
`nveglglessink`. To build alone:

```bash
make CUDA_VER=13.4
make CUDA_VER=13.4 install   # copies the plugin to <deepstream>/lib/gst-plugins/
```

Requires GStreamer, GLESv2, EGL and X11 development packages and the CUDA
toolkit (NVML stub). Links the BSP library `libnvbuf_fdmap.so` from
`LIB_INSTALL_DIR` (default `/opt/nvidia/deepstream/deepstream-9.2/lib/`).

## License

- `ext/eglgles/*`: MIT, with the original Collabora and NVIDIA notices kept in
  each file.
- `gst-libs/gst/egl/*` and the generated `config.h` (gst-plugins-bad 1.2.3 configure output): LGPL-2.0-only; see [COPYING.LIB](COPYING.LIB). `egl.c` and `egl.h` keep the Collabora notice and add an NVIDIA modifications notice (Copyright (c) 2017 NVIDIA CORPORATION & AFFILIATES).
- NVIDIA-authored `Makefile`, this README and `ext/eglgles/gstegljitter.*`:
  Apache-2.0.

Do not replace the per-file headers. See `THIRD_PARTY_LICENSES.txt` at the
repository root.
