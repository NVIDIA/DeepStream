#!/bin/bash
################################################################################
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

# usage v2xfusion/scripts/docker_run_ds3d_sensor_fusion_v2x_pipeline.sh {CONFIGFILE}

set -e

# debug
# set -x

NVDS_VERSION=${NVDS_VERSION:-9.3}
DEFAULT_CONFIG_FILE="ds3d_lidar_video_sensor_v2x_fusion.yaml"
TARGET_IMAGE="ghcr.io/nvidia/deepstream:${NVDS_VERSION}-triton-multiarch"
TARGET_DEVICE=$(uname -m)
TARGET_WORKSPACE=/opt/nvidia/deepstream/deepstream/sources/apps/sample_apps/deepstream-3d-lidar-sensor-fusion
TARGET_MODEL_ROOT=/opt/nvidia/deepstream/deepstream/samples/triton_model_repo/v2xfusion

function usage() {
    echo "usage: v2xfusion/scripts/docker_run_ds3d_sensor_fusion_v2x_pipeline.sh {CONFIGFILE}"
    echo "CONFIGFILE, optional, default: ${DEFAULT_CONFIG_FILE}"
}

function echo_red() {
    local msg="$1"
    echo -e "\033[31m ${msg} \033[0m"
}

CONFIG_FILE="ds3d_lidar_video_sensor_v2x_fusion.yaml"

if [[ $# -ge 1 ]]; then
    CONFIG_FILE=$1
else
    usage
    exit 1
fi

if [[ ! -d ./v2xfusion/models/v2xfusion/ ]];then
    echo_red "Please run sudo v2xfusion/scripts/docker_run_generate_v2x_trt_engine_model.sh to build model first"
    exit 1
fi

if [[ ! -d ./v2xfusion/example-data ]];then
    echo_red "Please download V2X-Seq-SPD-Example.zip from https://github.com/AIR-THU/DAIR-V2X?tab=readme-ov-file#dataset"
    echo_red "Put it to v2xfusion/scripts"
    echo_red "Then cd v2xfusion/scripts;./prepare.sh dataset"
    exit 1
fi

APP="/opt/nvidia/deepstream/deepstream/bin/deepstream-3d-lidar-sensor-fusion"
APP_CMD="-c ${CONFIG_FILE}"

[[ -z "$DISPLAY" ]] && (echo "Please export correct DISPLAY before running the pipeline."; exit -1)
xhost +

MOUNT_OPTIONS="-v /var/run/docker.sock:/var/run/docker.sock \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  "

# mount local sample data for test
MOUNT_OPTIONS+=" -v ./v2xfusion/example-data:${TARGET_WORKSPACE}/v2xfusion/example-data"
MOUNT_OPTIONS+=" -v ./v2xfusion/models/v2xfusion:${TARGET_MODEL_ROOT}"
MOUNT_OPTIONS+=" -v $(pwd):${TARGET_WORKSPACE}"

DOCKER_GPU_ARG="--gpus all"
if [[ "${TARGET_DEVICE}" = "x86_64" ]]; then
    DOCKER_GPU_ARG="--gpus all"
elif [[ "${TARGET_DEVICE}" = "aarch64" ]]; then
    DOCKER_GPU_ARG="--runtime nvidia"
else
    echo "Unsupported platform ${TARGET_DEVICE}"
    exit -1
fi

echo "Starting deepstream-3d-lidar-sensor-fusion pipeline for v2xfusion."
echo "docker run ${DOCKER_GPU_ARG} --rm --net=host ${MOUNT_OPTIONS} -w ${TARGET_WORKSPACE} -e DISPLAY=$DISPLAY --sig-proxy --privileged --entrypoint ${APP} ${TARGET_IMAGE} ${TARGET_WORKSPACE}/${APP_CMD}"

docker run \
    ${DOCKER_GPU_ARG} --rm --net=host \
    ${MOUNT_OPTIONS} \
    -w ${TARGET_WORKSPACE} \
    -e DISPLAY=$DISPLAY \
    --sig-proxy \
    --privileged \
    --entrypoint ${APP} \
    ${TARGET_IMAGE} \
    ${APP_CMD}
