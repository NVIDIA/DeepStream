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

CC:= g++

NVDS_VERSION:= 9.2

LIB_INSTALL_DIR?= /opt/nvidia/deepstream/deepstream-$(NVDS_VERSION)/lib/

CFLAGS:= -fPIC -DHAVE_CONFIG_H -std=c++14 -Wall -Werror -Wno-deprecated-declarations \
	-I ../../../includes \
	-I include \
	-I /usr/local/cuda-$(CUDA_VER)/include \
	-I /usr/include/x86_64-linux-gnu \
	-I ../../utils/nvdsinfer \
	$(shell pkg-config --cflags gstreamer-1.0 gstreamer-audio-1.0)

SRCS:= gstnvinferbase.cpp \
	gstnvinfer_property_parser.cpp \
	gstnvinfer_impl.cpp

TARGET_LIB:= libnvdsgst_inferbase.so

LIBS:= -shared -Wl,-no-undefined \
	-L /usr/local/cuda-$(CUDA_VER)/lib64 -lcudart \
	-L $(LIB_INSTALL_DIR) \
	-lnvds_infer -lnvds_meta -lnvdsgst_meta -lnvdsgst_helper \
	-lnvds_inferlogger \
	-lnvbufsurftransform -lnvbufsurface \
	-ldl -lpthread \
	-Wl,-rpath,$(LIB_INSTALL_DIR) \
	$(shell pkg-config --libs gstreamer-1.0 gstreamer-audio-1.0)

all: $(TARGET_LIB)

$(TARGET_LIB): $(SRCS)
	$(CC) -o $@ $^ $(CFLAGS) $(LIBS)

install: $(TARGET_LIB)
	cp -rv $(TARGET_LIB) $(LIB_INSTALL_DIR)

clean:
	rm -rf $(TARGET_LIB)
