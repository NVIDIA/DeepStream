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
# Builds libnvds_lljpeg.so: IJG libjpeg 9f with nvJPEG (GPU) acceleration
# added under GPU_ACCELERATE. dGPU only; Jetson uses the L4T JPEG stack.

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

IS_TEGRA:=$(wildcard /etc/nv_tegra_release)

LIB:= libnvds_lljpeg.so

SRCS:= jaricom.c jcapimin.c jcapistd.c jcarith.c jccoefct.c jccolor.c \
	jcdctmgr.c jchuff.c jcinit.c jcmainct.c jcmarker.c jcmaster.c \
	jcomapi.c jcparam.c jcprepct.c jcsample.c jctrans.c jdapimin.c \
	jdapistd.c jdarith.c jdatadst.c jdatasrc.c jdcoefct.c jdcolor.c \
	jddctmgr.c jdhuff.c jdinput.c jdmainct.c jdmarker.c jdmaster.c \
	jdmerge.c jdpostct.c jdsample.c jdtrans.c jerror.c jfdctflt.c \
	jfdctfst.c jfdctint.c jidctflt.c jidctfst.c jidctint.c jmemansi.c \
	jmemmgr.c jquant1.c jquant2.c jutils.c

PKGS:= glib-2.0

CFLAGS:= -fPIC -fpermissive -std=c++11 -DGPU_ACCELERATE -O2 \
	-I. \
	-I../../../includes \
	-I/usr/local/cuda-$(CUDA_VER)/include
CFLAGS+= $(shell pkg-config --cflags $(PKGS))

LIBS:= -shared -Wl,-no-undefined \
	-L/usr/local/cuda-$(CUDA_VER)/lib64/ -lnvjpeg -lcudart \
	-L$(LIB_INSTALL_DIR) -lnvbufsurface -lnvbufsurftransform \
	-Wl,-rpath,$(LIB_INSTALL_DIR) \
	-ldl
LIBS+= $(shell pkg-config --libs $(PKGS))

ifneq ($(IS_TEGRA),)

all install:
	@echo "Skipping $(LIB): dGPU only (Jetson uses the L4T JPEG libraries)"

else

all: $(LIB)

$(LIB): $(SRCS) Makefile
	$(CXX) -o $@ $(SRCS) $(CFLAGS) $(LIBS)

install: $(LIB)
	cp -rv $(LIB) $(LIB_INSTALL_DIR)

endif

clean:
	rm -rf $(LIB)

.PHONY: all install clean
