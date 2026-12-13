<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# nvds_lljpeg

Source for `libnvds_lljpeg.so`: the Independent JPEG Group's libjpeg 9f with
nvJPEG (GPU) encode and decode added under `GPU_ACCELERATE`. It is the JPEG
backend of the `nvjpegenc` / `nvjpegdec` plugin in
[`src/gst-plugins/gst-nvjpeg`](../../gst-plugins/gst-nvjpeg/).

dGPU only. On Jetson the Makefile does nothing; Jetson uses the L4T JPEG stack.

## Build

Built by `bash build/build.sh` in the `utils` stage, before the `gst-plugins`
stage that links against it. To build alone:

```bash
make CUDA_VER=13.4
make CUDA_VER=13.4 install   # copies the library to <deepstream>/lib/
```

Requires the CUDA toolkit (nvJPEG, CUDA runtime) and GLib development
packages. Links the BSP libraries `libnvbufsurface.so` and
`libnvbufsurftransform.so` from `LIB_INSTALL_DIR`
(default `/opt/nvidia/deepstream/deepstream-9.2/lib/`).

## License

This software is based in part on the work of the Independent JPEG Group.
The IJG terms are in [README](README) (the unmodified IJG README, which its
license requires to accompany the source).

- Every IJG source file carries `SPDX-License-Identifier: IJG`.
- Unmodified IJG files keep only their IJG notice.
- Files NVIDIA changed stay under the IJG license and carry an added
  "NVIDIA modifications" copyright notice next to the original IJG notice.
  The changes are:
  - nvJPEG support under `GPU_ACCELERATE` in `jcapimin.c`, `jcapistd.c`,
    `jcparam.c`, `jdapimin.c`, `jdapistd.c`, `jmemmgr.c`, `jmorecfg.h` and
    `jpeglib.h`; `jconfig.h` defines `TEGRA_ACCELERATE` when `GPU_ACCELERATE`
    is not set.
  - Tegra code under `TEGRA_ACCELERATE`, which this Makefile does not build.
  - Unconditional edits: `jcapimin.c` and `jdapimin.c` drop the
    `JPEG_LIB_VERSION` check; `jdapimin.c` keeps a caller-set
    `out_color_space`; `jdatadst.c` and `jdatasrc.c` hold the stdio buffer as
    a pointer instead of an inline array; `jpeglib.h` wraps the
    `JPEG_LIB_VERSION` macros in `#ifndef` and adds acceleration state fields
    to the compress and decompress structs and the `jpeg_destroy_surface`
    declaration; seven files include `jwrapper.h`, `jcapistd.c` and
    `jdapistd.c` include `<sys/time.h>` and `jdatasrc.c` includes
    `jpegint.h`; `jpegint.h` adds a `JPEGINT_H` include guard; `jcomapi.c` no
    longer clears `marker_list` in `jpeg_abort`; `jerror.h` adds error codes;
    `jmemansi.c` clears the pointer after free.
  - `jpeglib.h` also adds `ANDROID_RGB` color spaces under `ANDROID_RGB`.
- `jconfig.h` is the header libjpeg's `configure` generates from `jconfig.cfg`
  (jpeg-9f ships only the `jconfig.*` templates). This copy was generated from
  the libjpeg 8b `jconfig.cfg`, plus the NVIDIA block above.
- `jwrapper.h` is NVIDIA-authored and BSD-3-Clause. Seven files include it
  unconditionally, but its declarations apply only to Tegra builds.
- The NVIDIA-authored `Makefile` and this README are Apache-2.0.

Do not replace the per-file headers.
