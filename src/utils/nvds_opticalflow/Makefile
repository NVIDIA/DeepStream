# SPDX-FileCopyrightText: Copyright (c) 2019-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

CC:= g++
TARGET_DEVICE = $(shell $(CC) -dumpmachine | cut -f1 -d -)

NVDS_VERSION:=9.2

LIB_INSTALL_DIR?=/opt/nvidia/deepstream/deepstream-$(NVDS_VERSION)/lib/
VPI_DIR?=/opt/nvidia/vpi4

CFLAGS:= -fPIC -std=c++11 \
	-I. -INvOFInterface -I../../../includes \
	-I/usr/local/cuda-$(CUDA_VER)/include

SRCFILES:= dsopticalflow_dgpu.cpp dsinternalmemory.cpp

TARGET_LIB:= libnvds_opticalflow_dgpu.so
ORIN_LIB:= libnvds_opticalflow_orin.so
LIBS_TO_BUILD:= $(TARGET_LIB)

# Jetson optical flow uses the public VPI OFA backend. x86 and SBSA keep the
# dGPU library only. A native Jetson build has /etc/nv_tegra_release.
ifeq ($(TARGET_DEVICE),aarch64)
DEEPSTREAM_VARIANT ?= $(if $(shell test -r /proc/device-tree/model && tr -d '\000' </proc/device-tree/model | grep -F IGX),igx,$(if $(wildcard /etc/nv_tegra_release),tegra,sbsa))
ifeq ($(DEEPSTREAM_VARIANT),tegra)
LIBS_TO_BUILD += $(ORIN_LIB)
endif
endif

LIBS:= -shared -Wl,-no-undefined \
	-L/usr/local/cuda-$(CUDA_VER)/lib64/ -lcudart -lcuda \
	-ldl -lpthread

ORIN_LIBS:= -shared -Wl,-no-undefined \
	-L/usr/local/cuda-$(CUDA_VER)/lib64/ -lcudart -lcuda \
	-L$(LIB_INSTALL_DIR) -lnvbufsurface -lnvbufsurftransform \
	-L$(VPI_DIR)/lib/aarch64-linux-gnu \
	-L/usr/lib/aarch64-linux-gnu -L/usr/lib/aarch64-linux-gnu/nvidia \
	-l:libnvvpi.so.4 \
	-Wl,-rpath,$(LIB_INSTALL_DIR) -ldl -lpthread

all: $(LIBS_TO_BUILD)

$(TARGET_LIB): $(SRCFILES) Makefile
	$(CC) -o $@ $(SRCFILES) $(CFLAGS) $(LIBS)

$(ORIN_LIB): dsopticalflow_orin.cpp dsinternalmemory.cpp Makefile
	$(CC) -o $@ dsopticalflow_orin.cpp dsinternalmemory.cpp $(CFLAGS) \
		-I$(VPI_DIR)/include $(ORIN_LIBS)

install: $(LIBS_TO_BUILD)
	cp -rv $(LIBS_TO_BUILD) $(LIB_INSTALL_DIR)

clean:
	rm -rf $(TARGET_LIB) $(ORIN_LIB)
