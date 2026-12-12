################################################################################
# SPDX-FileCopyrightText: Copyright (c) 2018-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
################################################################################
#
# Builds libnvdsgst_jpeg.so (nvjpegenc / nvjpegdec) on top of libnvds_lljpeg.so
# from src/utils/nvds_lljpeg, which must be built and installed first.
# dGPU only; Jetson uses the L4T JPEG plugin.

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

CXX:= g++

NVDS_VERSION:=9.2

LIB_INSTALL_DIR?=/opt/nvidia/deepstream/deepstream-$(NVDS_VERSION)/lib/
GST_INSTALL_DIR?=/opt/nvidia/deepstream/deepstream-$(NVDS_VERSION)/lib/gst-plugins/

LLJPEG_DIR?=../../utils/nvds_lljpeg
# Where to link libnvds_lljpeg.so from; the utils stage installs it here.
LLJPEG_LIB_DIR?=$(LIB_INSTALL_DIR)

IS_TEGRA:=$(wildcard /etc/nv_tegra_release)

LIB:= libnvdsgst_jpeg.so

SRCS:= gstjpeg.c gstjpegdec.c gstjpegenc.c gstnvjpegbufferpool.c

PKGS:= gstreamer-1.0 gstreamer-base-1.0 gstreamer-video-1.0

CFLAGS:= -fPIC -fpermissive -std=c++11 -O2 \
	-DUSE_TARGET_GPU -DGPU_ACCELERATE \
	-DGETTEXT_PACKAGE=\"nvdsgst_jpeg\" \
	-I. \
	-I$(LLJPEG_DIR) \
	-I../../../includes \
	-I/usr/local/cuda-$(CUDA_VER)/include
CFLAGS+= $(shell pkg-config --cflags $(PKGS))

LIBS:= -shared -Wl,-no-undefined \
	-L/usr/local/cuda-$(CUDA_VER)/lib64/ -lcudart \
	-L$(LLJPEG_LIB_DIR) -lnvds_lljpeg \
	-L$(LIB_INSTALL_DIR) -lnvbufsurface \
	-Wl,-rpath,$(LIB_INSTALL_DIR) \
	-lpthread -ldl
LIBS+= $(shell pkg-config --libs $(PKGS))

ifneq ($(IS_TEGRA),)

all install:
	@echo "Skipping $(LIB): dGPU only (Jetson uses the L4T JPEG plugin)"

else

all: $(LIB)

$(LIB): $(SRCS) Makefile
	$(CXX) -o $@ $(SRCS) $(CFLAGS) $(LIBS)

install: $(LIB)
	cp -rv $(LIB) $(GST_INSTALL_DIR)

endif

clean:
	rm -rf $(LIB)

.PHONY: all install clean
