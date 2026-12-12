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
license requires to accompany the source) and in
[LICENSE.libnvmm_jpeg](LICENSE.libnvmm_jpeg).

- Every source file carries `SPDX-License-Identifier: IJG`.
- Unmodified IJG files keep only their IJG notice.
- Files NVIDIA changed stay under the IJG license and carry an added
  "NVIDIA modifications" copyright notice next to the original IJG notice. The changes are the nvJPEG paths under
  `GPU_ACCELERATE` in `jcapimin.c`, `jcapistd.c`, `jdapimin.c`, `jdapistd.c`,
  `jmemmgr.c` and `jpeglib.h`, plus smaller edits in other files that carry
  the NVIDIA header.
- `jwrapper.h` is NVIDIA-authored and Apache-2.0 (used only by Tegra builds).
- The NVIDIA-authored `Makefile` and this README are Apache-2.0.

Do not replace the per-file headers.
