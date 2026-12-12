# SPDX-FileCopyrightText: Copyright (c) 2017-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

CUDA_VER?=
# Require CUDA_VER for every goal except a clean-only invocation.
# A bare `make` has empty MAKECMDGOALS and still checks.
ifneq ($(filter-out clean,$(MAKECMDGOALS)),)
  _DS_NEED_CUDA_VER := 1
else ifeq ($(MAKECMDGOALS),)
  _DS_NEED_CUDA_VER := 1
endif
ifeq ($(_DS_NEED_CUDA_VER),1)
ifeq ($(CUDA_VER),)
  $(error "CUDA_VER is not set")
endif
endif

CC:= gcc

NVDS_VERSION:=9.2

GST_INSTALL_DIR?=/opt/nvidia/deepstream/deepstream-$(NVDS_VERSION)/lib/gst-plugins/
LIB_INSTALL_DIR?=/opt/nvidia/deepstream/deepstream-$(NVDS_VERSION)/lib/

LIB:= libnvdsgst_eglglessink.so

SRCS:= ext/eglgles/gsteglglessink.c \
	ext/eglgles/gstegladaptation.c \
	ext/eglgles/gstegljitter.c \
	ext/eglgles/gstegladaptation_egl.c \
	ext/eglgles/video_platform_wrapper.c \
	gst-libs/gst/egl/egl.c
OBJS:= $(SRCS:.c=.o)

# Desktop (x86 / SBSA / IGX) builds use the desktop EGL/X11 path. Jetson
# (Tegra) builds do not define IS_DESKTOP and use the Tegra driver libraries.
ifeq ($(wildcard /etc/nv_tegra_release),)
  PLATFORM_CFLAGS:= -DIS_DESKTOP
  PLATFORM_LDFLAGS:=
else
  PLATFORM_CFLAGS:=
  PLATFORM_LDFLAGS:= -L/usr/lib/aarch64-linux-gnu/tegra
endif

PKGS:= glib-2.0 gstreamer-1.0 gstreamer-base-1.0 gstreamer-video-1.0

CFLAGS:= -fPIC -DHAVE_X11 -DHAVE_CONFIG_H $(PLATFORM_CFLAGS) \
	-DDS_VERSION=\"9.2.1\" \
	-Igst-libs -I. -Iext/eglgles -I../../../includes \
	-I/usr/local/cuda-$(CUDA_VER)/include
CFLAGS+= $(shell pkg-config --cflags $(PKGS))

# NVML stub from the CUDA toolkit; the driver provides the real library at
# run time. Keep the stub directory out of the RPATH.
NVML_LIB?=$(or $(wildcard /usr/local/cuda-$(CUDA_VER)/lib64/stubs/libnvidia-ml.so),-lnvidia-ml)

LIBS:= -shared -Wl,-no-undefined $(PLATFORM_LDFLAGS) \
	-L/usr/local/cuda-$(CUDA_VER)/lib64/ -lcudart -lcuda $(NVML_LIB) \
	-L$(LIB_INSTALL_DIR) -lnvbuf_fdmap \
	-Wl,-rpath,$(LIB_INSTALL_DIR) \
	-lGLESv2 -lEGL -lX11 -lm
LIBS+= $(shell pkg-config --libs $(PKGS))

all: $(LIB)

%.o: %.c Makefile
	$(CC) -c -o $@ $(CFLAGS) $<

$(LIB): $(OBJS) Makefile
	$(CC) -o $@ $(OBJS) $(LIBS)

install: $(LIB)
	cp -rv $(LIB) $(GST_INSTALL_DIR)

clean:
	rm -rf $(OBJS) $(LIB)
