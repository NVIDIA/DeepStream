################################################################################
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
# Builds libgstnvdsseimeta.so: the GstVideoSEIMeta buffer meta used by
# nvv4l2decoder/nvv4l2 encoders, nvstreammux and libnvds_sei_serialization.

CXX:= g++

PKGS:= glib-2.0 gobject-2.0 gstreamer-1.0

NVDS_VERSION:=9.2

LIB_INSTALL_DIR?=/opt/nvidia/deepstream/deepstream-$(NVDS_VERSION)/lib/

CXXFLAGS:= -fPIC -O2 -Wall -Wextra
CXXFLAGS+= -I../../../includes
CXXFLAGS+= $(shell pkg-config --cflags $(PKGS))

SRCFILES:= gstnvdsseimeta.cpp

TARGET_LIB:= libgstnvdsseimeta.so

LIBS:= -shared -Wl,-no-undefined
LIBS+= $(shell pkg-config --libs $(PKGS))

all: $(TARGET_LIB)

$(TARGET_LIB): $(SRCFILES) ../../../includes/gstnvdsseimeta.h Makefile
	$(CXX) -o $@ $(SRCFILES) $(CXXFLAGS) $(LIBS)

install: $(TARGET_LIB)
	cp -rv $(TARGET_LIB) $(LIB_INSTALL_DIR)

clean:
	rm -rf $(TARGET_LIB)

.PHONY: all install clean
