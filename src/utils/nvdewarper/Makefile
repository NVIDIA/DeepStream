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

CC  := g++
NVCC := /usr/local/cuda-$(CUDA_VER)/bin/nvcc

NVDS_VERSION := 9.3

LIB_INSTALL_DIR?= /opt/nvidia/deepstream/deepstream-$(NVDS_VERSION)/lib/

SRC_DIR := Warp360/src
INC_DIR := Warp360/include

CFLAGS := -fPIC -std=c++11 \
	-I $(SRC_DIR) \
	-I $(INC_DIR) \
	-I /usr/local/cuda-$(CUDA_VER)/include

NVCCFLAGS := -std=c++11 -Xcompiler -fPIC \
	-I $(SRC_DIR) \
	-I $(INC_DIR)

CXX_SRCS := $(SRC_DIR)/NVWarp360.cpp \
            $(SRC_DIR)/MultiWarp360.cpp \
            $(SRC_DIR)/NVWarpCubeMap.cpp

CU_SRCS  := $(SRC_DIR)/NVWarp360Kernel.cu

CXX_OBJS := $(CXX_SRCS:.cpp=.o)
CU_OBJS  := $(CU_SRCS:.cu=.o)

TARGET_LIB := libnvds_dewarper.so

all: $(TARGET_LIB)

$(SRC_DIR)/%.o: $(SRC_DIR)/%.cpp
	$(CC) -c -o $@ $< $(CFLAGS)

$(SRC_DIR)/%.o: $(SRC_DIR)/%.cu
	$(NVCC) -c -o $@ $< $(NVCCFLAGS)

$(TARGET_LIB): $(CXX_OBJS) $(CU_OBJS)
	$(CC) -shared -Wl,-no-undefined -o $@ $^ \
		-L /usr/local/cuda-$(CUDA_VER)/lib64 -lcudart \
		-lm

install: $(TARGET_LIB)
	cp -rv $(TARGET_LIB) $(LIB_INSTALL_DIR)

clean:
	rm -rf $(CXX_OBJS) $(CU_OBJS) $(TARGET_LIB)
