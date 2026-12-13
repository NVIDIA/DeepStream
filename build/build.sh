#!/usr/bin/env bash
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

# Build and install all DeepStream components from this repository.
# Usage (run from repo root): bash build/build.sh [OPTIONS] [CUDA_VER=<family>] [TRT_VER=<ver>] [NVDS_VERSION=<ver>]
set -e

# Build stages are written to build/.stage-state as "DONE <name>".
# Dependency sub-stages (deps-*) use build/.stage-state.deps (install_opensource_deps.sh).
# Artifact sub-stages use build/.stage-state.artifacts (install_artifacts.sh).
readonly ARTIFACTS_STAGE='artifacts'
readonly DEPS_STAGE='deps'
readonly VALID_ONLY_STAGES=(
  gst-utils utils gst-plugins sample_apps
  tao_apps reference_apps service-maker
)

run_as_root() {
  if [[ "$(id -u)" -eq 0 ]]; then
    "$@"
  elif command -v sudo >/dev/null 2>&1; then
    if ! sudo -n true 2>/dev/null; then
      if [[ -r /dev/tty ]] && [[ -w /dev/tty ]]; then
        printf '==> Root privileges required for: %s\n' "$*" >/dev/tty
        sudo -v </dev/tty >/dev/tty 2>&1
      else
        echo "==> Root privileges required for: $*" >&2
        sudo -v
      fi
    fi
    sudo "$@"
  else
    echo "This step needs root privileges, but sudo was not found. Re-run as root or install sudo." >&2
    exit 1
  fi
}

find_cmake() {
  local candidate resolved
  local candidates=()

  [[ -n "${CMAKE_BIN:-}" ]] && candidates+=("$CMAKE_BIN")
  candidates+=("cmake" "/usr/bin/cmake")

  for candidate in "${candidates[@]}"; do
    if resolved=$(command -v "$candidate" 2>/dev/null) && "$resolved" --version >/dev/null 2>&1; then
      printf '%s\n' "$resolved"
      return 0
    fi
  done

  echo "Unable to find a working cmake. Install cmake or set CMAKE_BIN=/path/to/cmake." >&2
  exit 1
}

usage() {
  cat <<'EOF'
Usage: bash build/build.sh [OPTIONS] [CUDA_VER=<family>] [TRT_VER=<ver>] [NVDS_VERSION=<ver>] [CMAKE_BIN=<path>]

Build and install DeepStream open-source components from this repository.

Options:
  -h, --help              Show this help and exit
  --install-method     Artifact install method: deb (default) | tar
  --keep-assets           Keep the downloaded release assets in ./artifacts after a
                          successful build (default: delete them once the build succeeds)
  --skip-deps             Skip dependency install; do not read or write deps state
  --skip-artifacts        Skip artifact install; do not read or write artifacts state
  --only=STAGE[,STAGE]    Build only the named component stage(s); see below
  --resume                Skip stages already marked complete in build/.stage-state
  --verbose               Show stderr from sub-makes (no 2>/dev/null suppression)
  -j N                    Parallel jobs for make and cmake (default: nproc)
  --package               After a full build, package the install tree (deb + tar)
                          into build/ via build/package.sh
  --package-format=FMT    Package format: deb | tar | both (default: both);
                          implies --package
  --package-from=PATH     Package a complete extracted SDK runtime plus repo
                          sources; no downloads, compilation or system install
  --package-platform=NAME x86 | jetson | sbsa | igx (with --package-from)
  --include-untracked-sources Include non-ignored new sources for local validation
  --deepstream-libraries-wheel[=DIR]
                          Build the DeepStream Libraries wheel only. DIR defaults
                          to artifacts/.
  --deepstream-libraries-wheel-version=VERSION
                          Set the DeepStream Libraries wheel version (default: 1.4).

Component stages (--only=):
  gst-utils, utils, gst-plugins, sample_apps, tao_apps, reference_apps, service-maker

Full builds also run: artifacts (proprietary libs and samples via
scripts/install_artifacts.sh), deps (open-source dependencies), yolo (YOLO
custom lib), and install.sh (system integration).
These are not selectable via --only.

Release assets:
  On x86 and aarch64 (Jetson), the artifacts stage downloads the prebuilt
  release assets from the DeepStream GitHub release into ./artifacts (created
  if missing) with wget, then installs them. Only the assets for the selected
  install method are pulled: deb (default) pulls the .deb packages, tar pulls
  the tarballs. By default the downloaded assets are deleted once the whole
  build succeeds; pass --keep-assets to retain them. On SBSA no assets are
  downloaded (DeepStream is pre-installed in the container).

Stage state:
  build/.stage-state            — build stages (artifacts, deps, gst-utils, ...)
  build/.stage-state.deps       — dependency sub-stages (deps-opentelemetry, ...)
  build/.stage-state.artifacts  — artifact sub-stages (artifacts-proprietary-*, ...)
  Each completed stage is recorded as "DONE <name>". Without --resume, the
  relevant file is reset before that stage runs. With --resume, completed
  stages are skipped. Sub-stages are managed by scripts/install_artifacts.sh
  and scripts/install_opensource_deps.sh in their own state files; those scripts
  only honor resume when build.sh passes RESUME=1 (from --resume). Running them
  directly always reinstalls (RESUME defaults to 0).

Artifact install method (--install-method=):
  deb (default)  Download and install prebuilt Debian packages
                 (deepstream-binaries-*, deepstream-sample-data_*) with dpkg.
  tar            Download and extract the deepstream-binaries-* and
                 deepstream-sample-data_* tarballs into the opt install tree.

Packaging (--package / --package-format=):
  When --package (or --package-format=) is given, a full successful build is
  followed by build/package.sh, which stages the installed tree and emits a
  .deb and/or .tbz2 into build/. Skipped for --only= scoped builds.
  --package-from instead uses an existing complete SDK runtime directory.
  deb   Debian package only.
  tar   Tarball only.
  both  Both (default).

Environment variables (alternative to CLI):
  CUDA_VER                Toolkit family (13.4 x86; 13.2 Jetson/SBSA/IGX)
  TRT_VER                 Selected full TensorRT build (11.4.0.106 x86;
                          11.4.1.31 Jetson/SBSA/IGX)
  CUDNN_VERSION           Declared cuDNN baseline (9.27.0.42 x86;
                          9.20.0.46 Jetson/SBSA/IGX); does not install/verify compute packages
  NVDS_VERSION            MAJOR.MINOR.PATCH (default: 9.2.1); the install
                          tree uses MAJOR.MINOR only. It does not select the
                          proprietary-libs / sample-data asset names.
  GITHUB_RELEASE_TAG      GitHub release tag without the leading v
                          (default: 9.3.0). Used only to build the default
                          GITHUB_RELEASE_BASE.
  GITHUB_ASSET_VERSION    Version embedded in asset filenames (default: 9.3.0).
  GITHUB_RELEASE_BASE     Directory that contains those assets. Default:
                          https://github.com/NVIDIA/DeepStream/releases/download/v9.3.0
                          A custom value is the directory itself and is not
                          given another tag.
  INSTALL_METHOD          Artifact install method: deb (default) | tar
  CMAKE_BIN               Path to cmake binary
  PROTOC_ROOT             Explicit protoc distribution matching the selected
                          Triton SDK protobuf headers (copied to /opt/proto)
  DS_DEPS_WORK_ROOT        Existing writable parent for dependency build
                          directories (default: /tmp)
  DS_PACKAGE_OUTPUT_DIR   Package output directory (default: build/)
  DS_PACKAGE_STAGE_DIR    Package staging directory (default: build/.pkg-stage)

Examples:
  bash build/build.sh
  bash build/build.sh --install-method=tar
  bash build/build.sh --keep-assets
  bash build/build.sh --resume
  bash build/build.sh --only=gst-plugins --skip-deps
  bash build/build.sh --only=service-maker -j8
  bash build/build.sh --only=gst-plugins --verbose
  bash build/build.sh --package
  bash build/build.sh --package-format=deb
  bash build/build.sh --deepstream-libraries-wheel
  bash build/build.sh --deepstream-libraries-wheel=artifacts
  bash build/build.sh --deepstream-libraries-wheel-version=1.4
  CUDA_VER=13.4 bash build/build.sh --skip-deps
EOF
}

stage_is_done() {
  local stage=$1
  [[ -f "$STAGE_STATE_FILE" ]] && grep -qx "DONE ${stage}" "$STAGE_STATE_FILE"
}

commit_stage_state_tmp() {
  cat "${STAGE_STATE_FILE}.tmp" >"$STAGE_STATE_FILE"
  rm -f "${STAGE_STATE_FILE}.tmp"
}

mark_stage_done() {
  local stage=$1
  mkdir -p "$(dirname "$STAGE_STATE_FILE")"
  if [[ -f "$STAGE_STATE_FILE" ]]; then
    grep -vx "DONE ${stage}" "$STAGE_STATE_FILE" > "${STAGE_STATE_FILE}.tmp" 2>/dev/null || true
    commit_stage_state_tmp
  else
    : >"$STAGE_STATE_FILE"
  fi
  echo "DONE ${stage}" >>"$STAGE_STATE_FILE"
}

clear_stage_done() {
  local stage=$1
  [[ -f "$STAGE_STATE_FILE" ]] || return 0
  if grep -qx "DONE ${stage}" "$STAGE_STATE_FILE"; then
    grep -vx "DONE ${stage}" "$STAGE_STATE_FILE" > "${STAGE_STATE_FILE}.tmp" 2>/dev/null || true
    commit_stage_state_tmp
  fi
}

reset_stage_state() {
  if [[ ${#ONLY_STAGES[@]} -gt 0 ]]; then
    local stage
    for stage in "${ONLY_STAGES[@]}"; do
      clear_stage_done "$stage"
    done
    return
  fi

  : >"$STAGE_STATE_FILE"
}

is_igx_system() {
  [[ -r /proc/device-tree/model ]] || return 1
  [[ "$(tr -d '\0' < /proc/device-tree/model)" == *IGX* ]]
}

ARCH=$(uname -m)
case "$ARCH" in
  x86_64)  PLATFORM=x86 ;;
  aarch64)
    if [[ -f /etc/nv_tegra_release ]]; then
      PLATFORM=aarch64
    else
      PLATFORM=sbsa
    fi
    ;;
  *)        echo "Unsupported architecture: $ARCH"; exit 1 ;;
esac

select_stack_defaults() {
  case "$1" in
    x86)
      CUDA_VER_DEFAULT=13.4
      TRT_VER_DEFAULT=11.4.0.106
      CUDNN_VERSION_DEFAULT=9.27.0.42
      ;;
    jetson|aarch64|sbsa|igx)
      CUDA_VER_DEFAULT=13.2
      TRT_VER_DEFAULT=11.4.1.31
      CUDNN_VERSION_DEFAULT=9.20.0.46
      ;;
    *) echo "error: unsupported stack platform '$1'" >&2; exit 1 ;;
  esac
}

STACK_PLATFORM="$PLATFORM"
if [[ "$PLATFORM" == "aarch64" ]] && is_igx_system; then
  STACK_PLATFORM=igx
fi

SKIP_DEPS=0
# SBSA bare-metal DeepStream installation is not supported; artifacts are shipped
# inside the Docker container only. Skip the artifacts stage automatically on SBSA.
SKIP_ARTIFACTS=0
[[ "$PLATFORM" = "sbsa" ]] && SKIP_ARTIFACTS=1
VERBOSE=0
RESUME=0
# Downloaded release assets are removed after a successful build unless --keep-assets.
KEEP_ASSETS=0
ONLY_STAGES=()
JOBS=$(nproc 2>/dev/null || echo 4)
NVDS_VERSION=${NVDS_VERSION:-9.2.1}
INSTALL_METHOD=${INSTALL_METHOD:-deb}
DO_PACKAGE=0
PACKAGE_FORMAT=both
PACKAGE_FROM=""
PACKAGE_PLATFORM=""
PACKAGE_WORKTREE_SOURCES=0
BUILD_DEEPSTREAM_LIBRARIES_WHEEL=0
DEEPSTREAM_LIBRARIES_WHEEL_OUTPUT=
DEEPSTREAM_LIBRARIES_WHEEL_VERSION=1.4

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --skip-deps)       SKIP_DEPS=1 ;;
    --skip-artifacts)  SKIP_ARTIFACTS=1 ;;
    --keep-assets)     KEEP_ASSETS=1 ;;
    --resume)          RESUME=1 ;;
    --verbose)         VERBOSE=1 ;;
    --install-method=*)
      INSTALL_METHOD="${1#--install-method=}"
      ;;
    --install-method)
      shift
      if [[ $# -eq 0 ]]; then
        echo "error: --install-method requires a value (deb | tar)" >&2
        exit 1
      fi
      INSTALL_METHOD="$1"
      ;;
    --package)         DO_PACKAGE=1 ;;
    --package-from=*)
      PACKAGE_FROM="${1#*=}"; DO_PACKAGE=1
      [[ -n "$PACKAGE_FROM" ]] || { echo "error: --package-from requires a directory" >&2; exit 1; }
      ;;
    --package-platform=*) PACKAGE_PLATFORM="${1#*=}" ;;
    --include-untracked-sources) PACKAGE_WORKTREE_SOURCES=1 ;;
    --deepstream-libraries-wheel)
      BUILD_DEEPSTREAM_LIBRARIES_WHEEL=1
      ;;
    --deepstream-libraries-wheel=*)
      BUILD_DEEPSTREAM_LIBRARIES_WHEEL=1
      DEEPSTREAM_LIBRARIES_WHEEL_OUTPUT="${1#--deepstream-libraries-wheel=}"
      if [[ -z "$DEEPSTREAM_LIBRARIES_WHEEL_OUTPUT" ]]; then
        echo "error: --deepstream-libraries-wheel requires a non-empty output directory" >&2
        exit 1
      fi
      ;;
    --deepstream-libraries-wheel-version=*)
      BUILD_DEEPSTREAM_LIBRARIES_WHEEL=1
      DEEPSTREAM_LIBRARIES_WHEEL_VERSION="${1#--deepstream-libraries-wheel-version=}"
      if [[ -z "$DEEPSTREAM_LIBRARIES_WHEEL_VERSION" ]]; then
        echo "error: --deepstream-libraries-wheel-version requires a non-empty version" >&2
        exit 1
      fi
      ;;
    --deepstream-libraries-wheel-version)
      shift
      if [[ $# -eq 0 ]]; then
        echo "error: --deepstream-libraries-wheel-version requires a version" >&2
        exit 1
      fi
      BUILD_DEEPSTREAM_LIBRARIES_WHEEL=1
      DEEPSTREAM_LIBRARIES_WHEEL_VERSION="$1"
      ;;
    --package-format=*)
      DO_PACKAGE=1
      PACKAGE_FORMAT="${1#--package-format=}"
      ;;
    --package-format)
      shift
      if [[ $# -eq 0 ]]; then
        echo "error: --package-format requires a value (deb | tar | both)" >&2
        exit 1
      fi
      DO_PACKAGE=1
      PACKAGE_FORMAT="$1"
      ;;
    --only=*)
      IFS=',' read -ra _only_parts <<< "${1#--only=}"
      ONLY_STAGES+=("${_only_parts[@]}")
      ;;
    --only)
      shift
      if [[ $# -eq 0 ]]; then
        echo "error: --only requires a stage name" >&2
        exit 1
      fi
      IFS=',' read -ra _only_parts <<< "$1"
      ONLY_STAGES+=("${_only_parts[@]}")
      ;;
    -j)
      shift
      if [[ $# -eq 0 ]]; then
        echo "error: -j requires a job count" >&2
        exit 1
      fi
      JOBS="$1"
      ;;
    -j[0-9]*)
      JOBS="${1#-j}"
      ;;
    CUDA_VER=*)
      CUDA_VER="${1#CUDA_VER=}"
      ;;
    TRT_VER=*)
      TRT_VER="${1#TRT_VER=}"
      ;;
    CUDNN_VERSION=*)
      CUDNN_VERSION="${1#CUDNN_VERSION=}"
      ;;
    NVDS_VERSION=*)
      NVDS_VERSION="${1#NVDS_VERSION=}"
      ;;
    CMAKE_BIN=*)
      CMAKE_BIN="${1#CMAKE_BIN=}"
      ;;
    *)
      echo "error: unknown argument: $1 (try --help)" >&2
      exit 1
      ;;
  esac
  shift
done

# A supplied runtime may target a different architecture than this packaging
# host. Select only defaults here; explicit environment/CLI values still win.
if [[ -n "$PACKAGE_FROM" && -n "$PACKAGE_PLATFORM" ]]; then
  STACK_PLATFORM="$PACKAGE_PLATFORM"
fi
select_stack_defaults "$STACK_PLATFORM"
CUDA_VER=${CUDA_VER-$CUDA_VER_DEFAULT}
TRT_VER=${TRT_VER-$TRT_VER_DEFAULT}
CUDNN_VERSION=${CUDNN_VERSION-$CUDNN_VERSION_DEFAULT}
if [[ ! "$CUDA_VER" =~ ^[0-9]+\.[0-9]+$ ]]; then
  echo "error: invalid CUDA_VER='$CUDA_VER' (expected toolkit family, e.g. 13.4)" >&2
  exit 1
fi
if [[ -n "$TRT_VER" && ! "$TRT_VER" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]] ||
    [[ -z "$TRT_VER" ]]; then
  echo "error: invalid TRT_VER='$TRT_VER' (expected full upstream major.minor.patch.build)" >&2
  exit 1
fi
export CUDA_VER TRT_VER

# NVDS_VERSION must be MAJOR.MINOR.PATCH (default: 9.2.1). MAJOR.MINOR alone is
# rejected so install paths and packaging stay unambiguous; the install tree
# and every downstream make/install.sh invocation use the truncated
# MAJOR.MINOR form below.
if [[ ! "$NVDS_VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
  echo "error: invalid NVDS_VERSION='$NVDS_VERSION' (expected MAJOR.MINOR.PATCH, e.g. 9.2.1)" >&2
  exit 1
fi
NVDS_FULL_VERSION="$NVDS_VERSION"
NVDS_VERSION="${NVDS_FULL_VERSION%.*}"

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
STAGE_STATE_FILE="$SCRIPT_DIR/.stage-state"
DEPS_STAGE_STATE_FILE="$SCRIPT_DIR/.stage-state.deps"
ARTIFACTS_STAGE_STATE_FILE="$SCRIPT_DIR/.stage-state.artifacts"

# build.sh lives in build/; cd to the repo root so relative paths resolve.
cd "$SCRIPT_DIR/.."
ARTIFACTS_DIR="$(pwd)/artifacts"

if [[ -n "$PACKAGE_FROM" && "$BUILD_DEEPSTREAM_LIBRARIES_WHEEL" -eq 1 ]]; then
  echo "error: --package-from cannot be combined with wheel builds" >&2
  exit 1
fi
if [[ "$BUILD_DEEPSTREAM_LIBRARIES_WHEEL" -eq 1 ]]; then
  if [[ -z "$DEEPSTREAM_LIBRARIES_WHEEL_OUTPUT" ]]; then
    DEEPSTREAM_LIBRARIES_WHEEL_OUTPUT="$(pwd)/artifacts"
  elif [[ "$DEEPSTREAM_LIBRARIES_WHEEL_OUTPUT" != /* ]]; then
    DEEPSTREAM_LIBRARIES_WHEEL_OUTPUT="$(pwd)/$DEEPSTREAM_LIBRARIES_WHEEL_OUTPUT"
  fi

  echo "==> Building DeepStream Libraries wheel"
  (
    cd deepstream_libraries/build
    bash build_package.sh "$DEEPSTREAM_LIBRARIES_WHEEL_OUTPUT" \
      "$DEEPSTREAM_LIBRARIES_WHEEL_VERSION"
  )
  exit 0
fi

want_stage() {
  local stage=$1
  if [[ ${#ONLY_STAGES[@]} -eq 0 ]]; then
    return 0
  fi
  local s
  for s in "${ONLY_STAGES[@]}"; do
    if [[ "$s" = "$stage" ]]; then
      return 0
    fi
  done
  return 1
}

case "$INSTALL_METHOD" in
  deb|tar) ;;
  *) echo "error: invalid --install-method '$INSTALL_METHOD' (valid: deb | tar)" >&2; exit 1 ;;
esac

case "$PACKAGE_FORMAT" in
  deb|tar|both) ;;
  *) echo "error: invalid --package-format '$PACKAGE_FORMAT' (valid: deb | tar | both)" >&2; exit 1 ;;
esac

# Repackage a complete, already-built SDK without installing it or rebuilding
# public components. This is deliberately distinct from the source-build path.
if [[ -n "$PACKAGE_FROM" ]]; then
  if [[ ${#ONLY_STAGES[@]} -ne 0 || "$RESUME" -eq 1 || "$BUILD_DEEPSTREAM_LIBRARIES_WHEEL" -eq 1 ]]; then
    echo "error: --package-from cannot be combined with --only, --resume or wheel builds" >&2
    exit 1
  fi
  _package_args=(--format="$PACKAGE_FORMAT" --runtime-root="$PACKAGE_FROM")
  case "$PACKAGE_PLATFORM" in
    x86) _package_args+=(--arch=amd64) ;;
    jetson|sbsa|igx) _package_args+=(--arch=arm64) ;;
  esac
  [[ -z "$PACKAGE_PLATFORM" ]] || _package_args+=(--platform="$PACKAGE_PLATFORM")
  [[ "$PACKAGE_WORKTREE_SOURCES" -eq 0 ]] || _package_args+=(--include-untracked-sources)
  [[ ! -v DS_PACKAGE_OUTPUT_DIR ]] || _package_args+=("--output-dir=$DS_PACKAGE_OUTPUT_DIR")
  [[ ! -v DS_PACKAGE_STAGE_DIR ]] || _package_args+=("--stage-dir=$DS_PACKAGE_STAGE_DIR")
  exec env NVDS_VERSION="$NVDS_FULL_VERSION" CUDA_VER="$CUDA_VER" TRT_VER="$TRT_VER" \
    bash "$SCRIPT_DIR/package.sh" "${_package_args[@]}"
fi
if [[ -n "$PACKAGE_PLATFORM" || "$PACKAGE_WORKTREE_SOURCES" -ne 0 ]]; then
  echo "error: --package-platform and --include-untracked-sources require --package-from" >&2
  exit 1
fi

if [[ "$PLATFORM" == sbsa && ! -f /.dockerenv && ! -f /run/.containerenv ]]; then
  echo "error: SBSA source builds require the matching DeepStream SBSA container; bare-metal installation is unsupported." >&2
  exit 1
fi

for s in "${ONLY_STAGES[@]}"; do
  valid=0
  for v in "${VALID_ONLY_STAGES[@]}"; do
    if [[ "$s" = "$v" ]]; then
      valid=1
      break
    fi
  done
  if [[ "$valid" -eq 0 ]]; then
    echo "error: unknown --only stage '$s' (valid: ${VALID_ONLY_STAGES[*]})" >&2
    exit 1
  fi
done

_triton_build_client_root="${TRITON_GRPC_CLIENT-/opt/tritonclient}"
# Dependency preparation normalizes the SDK into /opt/tritonclient. Only link
# directly to its original location when the caller explicitly skips that step.
if [[ "$SKIP_DEPS" -eq 1 && -v TRITON_CLIENT_SDK_ROOT && ! -v TRITON_GRPC_CLIENT ]]; then
  _triton_build_client_root="$TRITON_CLIENT_SDK_ROOT"
fi
STACK_STATE="STACK platform=$STACK_PLATFORM CUDA_VER=$CUDA_VER TRT_VER=${TRT_VER:-system} CUDNN_VERSION=$CUDNN_VERSION NVDS_VERSION=$NVDS_FULL_VERSION"
if [[ "$PLATFORM" == x86 ]]; then
  # Old DONE markers must not reuse a tracker built against the 4.1.3 baseline.
  STACK_STATE+=" VPI_VERSION=4.1.4"
fi
printf -v _provider_value '%q' "$_triton_build_client_root"
STACK_STATE+=" TRITON_BUILD_CLIENT_ROOT=$_provider_value"
for _provider in VPI_DIR TORCH_PATH TRT_INCLUDE_DIR TRT_LIB_DIR EIGEN_INCLUDE_DIR JSON_INCLUDE_DIR DEEPSTREAM_VARIANT TRITON_CLIENT_SDK_ROOT TRITON_GRPC_CLIENT PROTOC_ROOT DS_DEPS_WORK_ROOT DS_PACKAGE_OUTPUT_DIR DS_PACKAGE_STAGE_DIR; do
  if [[ -v "$_provider" ]]; then
    printf -v _provider_value '%q' "${!_provider}"
    STACK_STATE+=" $_provider=$_provider_value"
  fi
done
if [[ -f "$STAGE_STATE_FILE" ]]; then
  if ! grep -qxF "$STACK_STATE" "$STAGE_STATE_FILE"; then
    if [[ "$RESUME" -eq 1 ]]; then
      echo "error: --resume state belongs to another or an unknown compute stack." >&2
      echo "Clean old component objects explicitly, then rerun without --resume." >&2
      exit 1
    fi
    # A scoped rebuild must not attach the new stack to another stack's DONE
    # markers for stages that it did not rebuild. This does not clean objects.
    : > "$STAGE_STATE_FILE"
  fi
fi
if [[ "$RESUME" -eq 0 ]]; then
  reset_stage_state
fi
if ! grep -qxF "$STACK_STATE" "$STAGE_STATE_FILE" 2>/dev/null; then
  printf '%s\n' "$STACK_STATE" >> "$STAGE_STATE_FILE"
fi

begin_stage() {
  local stage=$1
  if ! want_stage "$stage"; then
    return 1
  fi
  if [[ "$RESUME" -eq 1 ]] && stage_is_done "$stage"; then
    echo "==> Stage: $stage (skipped, already complete)"
    return 1
  fi
  echo "==> Stage: $stage"
  return 0
}

finish_stage() {
  local stage=$1
  mark_stage_done "$stage"
  echo "    $stage: complete"
}

stage_had_failures() {
  local before=$1
  [[ "${#FAILED_BUILDS[@]}" -gt "$before" ]]
}

# GitHub Release *tag* the proprietary-libs / sample-data assets are attached to.
# Default only (not derived from NVDS_VERSION). The tag does not necessarily
# match the assets' own filename version (see GITHUB_ASSET_VERSION below): new
# patch-release assets are uploaded onto the existing tag rather than cutting a
# new tag each patch. GITHUB_RELEASE_BASE overrides the download directory.
# The default tag is v9.3.0 before that release's assets are uploaded.
GITHUB_RELEASE_TAG="${GITHUB_RELEASE_TAG:-9.3.0}"

# Version embedded in the release asset filenames themselves (deepstream-binaries-*,
# deepstream-sample-data_*, …). The default is 9.3.0 before those assets are
# uploaded. An explicit GITHUB_ASSET_VERSION still overrides it.
GITHUB_ASSET_VERSION="${GITHUB_ASSET_VERSION:-9.3.0}"

# Directory containing the release assets. The default keeps the GitHub tag
# path as v9.3.0. An explicit base is used unchanged, without another tag.
GITHUB_RELEASE_BASE="${GITHUB_RELEASE_BASE:-https://github.com/NVIDIA/DeepStream/releases/download/v${GITHUB_RELEASE_TAG}}"
GITHUB_RELEASE_BASE="${GITHUB_RELEASE_BASE%/}"
# Track what we downloaded so it can be cleaned up after a successful build.
DOWNLOADED_ASSETS=()
ARTIFACTS_DIR_CREATED=0

# Download a single release asset into ARTIFACTS_DIR (skip if already present).
download_asset() {
  local name=$1
  local url="$GITHUB_RELEASE_BASE/$name"
  local dest="$ARTIFACTS_DIR/$name"

  if [[ -s "$dest" ]]; then
    echo "    already present, skipping download: $name"
    DOWNLOADED_ASSETS+=("$dest")
    return 0
  fi
  if ! command -v wget >/dev/null 2>&1; then
    echo "error: wget is required to download release assets but was not found." >&2
    exit 1
  fi
  echo "    downloading $url"
  if ! wget -q --show-progress -O "$dest" "$url"; then
    rm -f "$dest"
    echo "error: failed to download $url" >&2
    exit 1
  fi
  DOWNLOADED_ASSETS+=("$dest")
}

# Fetch the release assets needed for the selected install method and platform.
# deb (default) pulls only the .deb packages; tar pulls only the tarballs.
# Sample data is common to x86 and aarch64; the binaries asset is platform-specific.
download_release_assets() {
  local sample_asset binaries_asset
  if [[ "$INSTALL_METHOD" == "deb" ]]; then
    sample_asset="deepstream-sample-data_${GITHUB_ASSET_VERSION}.deb"
    case "$PLATFORM" in
      x86)     binaries_asset="deepstream-binaries-x86_${GITHUB_ASSET_VERSION}_amd64.deb" ;;
      aarch64) binaries_asset="deepstream-binaries-aarch64_${GITHUB_ASSET_VERSION}_arm64.deb" ;;
      *) echo "error: unsupported platform for asset download: $PLATFORM" >&2; exit 1 ;;
    esac
  else
    sample_asset="deepstream-sample-data_${GITHUB_ASSET_VERSION}.tar.gz"
    case "$PLATFORM" in
      x86)     binaries_asset="deepstream-binaries-x86_${GITHUB_ASSET_VERSION}.tar.gz" ;;
      aarch64) binaries_asset="deepstream-binaries-aarch64_${GITHUB_ASSET_VERSION}.tar.gz" ;;
      *) echo "error: unsupported platform for asset download: $PLATFORM" >&2; exit 1 ;;
    esac
  fi

  echo "==> Downloading release assets (method=$INSTALL_METHOD) into $ARTIFACTS_DIR"
  if [[ ! -d "$ARTIFACTS_DIR" ]]; then
    mkdir -p "$ARTIFACTS_DIR"
  fi
  ARTIFACTS_DIR_CREATED=1
  download_asset "$sample_asset"
  download_asset "$binaries_asset"
}

# Remove the assets downloaded this run once the whole build has succeeded,
# unless the user asked to keep them via --keep-assets.
cleanup_downloaded_assets() {
  if [[ "$KEEP_ASSETS" -eq 1 ]]; then
    if [[ ${#DOWNLOADED_ASSETS[@]} -gt 0 ]]; then
      echo "==> Keeping downloaded release assets in $ARTIFACTS_DIR (--keep-assets)"
    fi
    return 0
  fi
  [[ ${#DOWNLOADED_ASSETS[@]} -eq 0 ]] && return 0

  echo "==> Removing downloaded release assets (pass --keep-assets to retain them)"
  local f
  for f in "${DOWNLOADED_ASSETS[@]}"; do
    rm -f "$f" && echo "    removed $(basename "$f")"
  done
  # If we created the artifacts directory this run and it is now empty, remove it.
  if [[ "$ARTIFACTS_DIR_CREATED" -eq 1 ]] && [[ -d "$ARTIFACTS_DIR" ]] && \
     [[ -z "$(ls -A "$ARTIFACTS_DIR" 2>/dev/null)" ]]; then
    rmdir "$ARTIFACTS_DIR" && echo "    removed empty $ARTIFACTS_DIR"
  fi
}

# Build x86-only 3rdparty plugins and v4l2 libs from src/3rdparty.
# Convert must install first: libv4l2 links against libnvv4lconvert.
# gst-v4l2 then links against libnvv4l2.
build_3rdparty() {
  local dest="src/3rdparty"
  local dir

  if [[ "$PLATFORM" != "x86" ]]; then
    echo "Skipping 3rdparty gst-nvunixfd/gst-v4l2/v4l2 on $PLATFORM (x86 only)"
    return 0
  fi

  for dir in \
    "$dest/v4l2/libv4lconvert" \
    "$dest/v4l2/libv4l2" \
    "$dest/gst-nvunixfd" \
    "$dest/gst-v4l2"; do
    if [[ ! -f "$dir/Makefile" ]]; then
      echo "error: missing $dir/Makefile" >&2
      FAILED_BUILDS+=("$dir")
      continue
    fi
    echo "Building $dir"
    if run_submake -C "$dir" "${MK[@]}"; then
      run_submake -C "$dir" "${MK[@]}" install || FAILED_BUILDS+=("$dir (install)")
    else
      FAILED_BUILDS+=("$dir")
    fi
  done
}

run_submake() {
  if [[ "$VERBOSE" -eq 1 ]]; then
    run_as_root make -j"$JOBS" "$@"
  else
    run_submake_quiet "$@"
  fi
}

run_submake_quiet() {
  run_as_root make -j"$JOBS" "$@" 2>/dev/null
}

run_user_make() {
  if [[ "$VERBOSE" -eq 1 ]]; then
    make -j"$JOBS" "$@"
  else
    make -j"$JOBS" "$@" 2>/dev/null
  fi
}

CMAKE_BIN=$(find_cmake)
# Scratch build trees are kept across runs so cmake can build incrementally.
# /tmp is sticky, so a fixed path is unusable once another account (or an
# earlier "sudo build.sh") owns it: the stale-cache guard below cannot remove
# what it does not own. Scope the paths by uid so each account gets its own.
SM_SCRATCH_ID=$(id -u)
SM_APP_BUILD=${TMPDIR:-/tmp}/ds-sm-apps-$SM_SCRATCH_ID
SM_MOD_BUILD=${TMPDIR:-/tmp}/ds-sm-modules-$SM_SCRATCH_ID
SM_PYTHON_BUILD=${TMPDIR:-/tmp}/ds-sm-python-$SM_SCRATCH_ID

BUILD_LOG="$SCRIPT_DIR/build.log"
: >"$BUILD_LOG"
exec > >(tee "$BUILD_LOG") 2>&1

echo "==> Build log: $BUILD_LOG (overwritten each run)"
echo "==> Building PLATFORM=$PLATFORM CUDA_VER=$CUDA_VER NVDS_VERSION=$NVDS_VERSION (outputs to /opt/nvidia/deepstream/deepstream-${NVDS_VERSION}/)"
echo "==> Declared compute baseline: TensorRT=${TRT_VER:-installed legacy} cuDNN=$CUDNN_VERSION (not an installed-version verification)"
echo "==> Using cmake: $CMAKE_BIN (jobs: $JOBS)"
if [[ ${#ONLY_STAGES[@]} -gt 0 ]]; then
  echo "==> Scoped build: ${ONLY_STAGES[*]}"
fi
if [[ "$SKIP_DEPS" -eq 1 ]]; then
  echo "==> Skipping deps stage (--skip-deps; $DEPS_STAGE_STATE_FILE is unchanged)"
fi
if [[ "$SKIP_ARTIFACTS" -eq 1 ]]; then
  if [[ "$PLATFORM" = "sbsa" ]]; then
    echo "==> Skipping artifacts stage (SBSA: bare-metal DS installation not supported; use Docker)"
  else
    echo "==> Skipping artifacts stage (--skip-artifacts; $ARTIFACTS_STAGE_STATE_FILE is unchanged)"
  fi
else
  echo "==> Artifact install method: $INSTALL_METHOD (override with --install-method=deb|tar)"
  echo "==> Artifact version pinned to $GITHUB_ASSET_VERSION (source: $GITHUB_RELEASE_BASE)"
fi
if [[ "$RESUME" -eq 1 ]]; then
  echo "==> Resume enabled: skipping stages already complete in $STAGE_STATE_FILE"
fi

MK=("CUDA_VER=$CUDA_VER" "NVDS_VERSION=$NVDS_VERSION")
[[ "$PLATFORM" != sbsa ]] || MK+=("AARCH64_IS_SBSA=1")
[[ -z "$TRT_VER" ]] || MK+=("TRT_VER=$TRT_VER")
if [[ ! -v DEEPSTREAM_VARIANT ]]; then
  case "$STACK_PLATFORM" in
    igx) MK+=("DEEPSTREAM_VARIANT=igx") ;;
    aarch64) MK+=("DEEPSTREAM_VARIANT=tegra") ;;
    sbsa) MK+=("DEEPSTREAM_VARIANT=sbsa") ;;
  esac
fi
# sudo normally strips caller environment. Keep explicit dependency providers
# as individual make arguments for both build and install, including path spaces.
for _provider in VPI_DIR TORCH_PATH TRT_INCLUDE_DIR TRT_LIB_DIR EIGEN_INCLUDE_DIR JSON_INCLUDE_DIR DEEPSTREAM_VARIANT; do
  if [[ -v "$_provider" ]]; then
    MK+=("$_provider=${!_provider}")
  fi
done
MK+=("TRITON_GRPC_CLIENT=$_triton_build_client_root")
FAILED_BUILDS=()

DS_ROOT="/opt/nvidia/deepstream/deepstream-${NVDS_VERSION}"

finalize_install() {
  run_as_root rm -f -- "$DS_ROOT/lib/libnvds_nmos.so" "$DS_ROOT/lib/libnvds_vpicanmatch.so"
  echo "==> Running install.sh (NVDS_VERSION=$NVDS_FULL_VERSION)"
  # The loader must discover the same external client used during linking,
  # including when dependency installation was skipped. sudo strips this env.
  run_as_root env NVDS_VERSION="$NVDS_FULL_VERSION" \
    TRITON_CLIENT_SDK_ROOT="$_triton_build_client_root" \
    bash "$SCRIPT_DIR/../scripts/install.sh"
}

# Package the freshly installed tree into a Debian package and/or tarball via
# build/package.sh. Runs only for full builds and only when the user opts in
# with --package / --package-format. Artifacts are written to build/ unless
# DS_PACKAGE_OUTPUT_DIR selects another directory.
run_package() {
  echo "==> Packaging DeepStream (format=$PACKAGE_FORMAT) via build/package.sh"
  local package_platform="$STACK_PLATFORM"
  [[ "$package_platform" != aarch64 ]] || package_platform=jetson
  local package_args=("--format=$PACKAGE_FORMAT" "--platform=$package_platform")
  [[ ! -v DS_PACKAGE_OUTPUT_DIR ]] || package_args+=("--output-dir=$DS_PACKAGE_OUTPUT_DIR")
  [[ ! -v DS_PACKAGE_STAGE_DIR ]] || package_args+=("--stage-dir=$DS_PACKAGE_STAGE_DIR")
  env NVDS_VERSION="$NVDS_FULL_VERSION" CUDA_VER="$CUDA_VER" TRT_VER="$TRT_VER" \
    bash "$SCRIPT_DIR/package.sh" "${package_args[@]}"
}

# ---------------------------------------------------------------------------
# Stage: artifacts (proprietary libs + sample payloads)
# ---------------------------------------------------------------------------
if [[ "$SKIP_ARTIFACTS" -eq 0 ]] && begin_stage "$ARTIFACTS_STAGE"; then
  if [[ "$RESUME" -eq 0 ]]; then
    mkdir -p "$(dirname "$ARTIFACTS_STAGE_STATE_FILE")"
    : >"$ARTIFACTS_STAGE_STATE_FILE"
  fi
  download_release_assets
  run_as_root env NVDS_VERSION="$NVDS_FULL_VERSION" PLATFORM="$PLATFORM" \
    INSTALL_METHOD="$INSTALL_METHOD" \
    ARTIFACTS_DIR="$ARTIFACTS_DIR" \
    ARTIFACTS_STAGE_STATE_FILE="$ARTIFACTS_STAGE_STATE_FILE" \
    RESUME="$RESUME" \
    GITHUB_RELEASE_TAG="$GITHUB_RELEASE_TAG" \
    GITHUB_ASSET_VERSION="$GITHUB_ASSET_VERSION" \
    GITHUB_RELEASE_BASE="$GITHUB_RELEASE_BASE" \
    bash "$SCRIPT_DIR/../scripts/install_artifacts.sh"
  run_as_root rm -f -- "$DS_ROOT/lib/libnvds_nmos.so" "$DS_ROOT/lib/libnvds_vpicanmatch.so"

  finish_stage "$ARTIFACTS_STAGE"
fi

# ---------------------------------------------------------------------------
# Stage: deps
# ---------------------------------------------------------------------------
if [[ "$SKIP_DEPS" -eq 0 ]] && begin_stage "$DEPS_STAGE"; then
  if [[ "$RESUME" -eq 0 ]]; then
    mkdir -p "$(dirname "$DEPS_STAGE_STATE_FILE")"
    : >"$DEPS_STAGE_STATE_FILE"
  fi
  # Preserve explicit providers through sudo without converting an unset
  # variable into an explicit empty value (the helpers reject the latter).
  _deps_provider_env=()
  for _provider in VPI_DIR TORCH_PATH PROTOC_ROOT DS_DEPS_WORK_ROOT; do
    [[ ! -v "$_provider" ]] || _deps_provider_env+=("$_provider=${!_provider}")
  done
  run_as_root env NVDS_VERSION="$NVDS_FULL_VERSION" PLATFORM="$PLATFORM" \
    DEPS_STAGE_STATE_FILE="$DEPS_STAGE_STATE_FILE" \
    TRITON_CLIENT_SDK_ROOT="${TRITON_CLIENT_SDK_ROOT-/opt/tritonclient}" \
    RESUME="$RESUME" \
    "${_deps_provider_env[@]}" \
    bash "$SCRIPT_DIR/../scripts/install_opensource_deps.sh"
  finish_stage "$DEPS_STAGE"
fi

# ---------------------------------------------------------------------------
# Stage: gst-utils
# ---------------------------------------------------------------------------
if begin_stage gst-utils; then
  _fb_before=${#FAILED_BUILDS[@]}
  # Order matters: libnvds_meta and libnvds_stats no longer ship in the
  # prebuilt artifacts, so the leaf utils that provide them must be built here
  # even though the utils stage — which runs later — builds them again.
  # gst-nvdsmeta then supplies libnvdsgst_meta for gstnvdscustomhelper, and
  # nvds_rest_server comes last since it needs both libnvds_stats and
  # libnvdsgst_customhelper.
  for dir in \
    src/gst-utils/gst-nvdsseimeta \
    src/gst-utils/gstnvcustomhelper \
    src/gst-utils/gstnvdshelper \
    src/gst-utils/gst-nvdssr \
    src/gst-utils/gst-nvdstensor \
    src/utils/nvdsmeta \
    src/utils/nvds_stats \
    src/gst-utils/gst-nvdsmeta \
    src/gst-utils/gstnvdscustomhelper \
    src/utils/nvds_rest_server; do
    if [[ "$PLATFORM" == "aarch64" && "$dir" == src/gst-utils/gst-nvdsseimeta ]]; then
      echo "Skipping $dir on Jetson (provided by the L4T BSP)"
      continue
    fi
    if run_submake -C "$dir" "${MK[@]}"; then
      run_submake -C "$dir" "${MK[@]}" install || FAILED_BUILDS+=("$dir (install)")
    else
      FAILED_BUILDS+=("$dir")
    fi
  done
  if [[ "$PLATFORM" == "aarch64" ]]; then
    dir=src/gst-utils/gst-nvipcmeta
    if run_submake -C "$dir" "${MK[@]}"; then
      run_submake -C "$dir" "${MK[@]}" install || FAILED_BUILDS+=("$dir (install)")
    else
      FAILED_BUILDS+=("$dir")
    fi
  else
    echo "Skipping gst-nvipcmeta on $PLATFORM (Jetson/aarch64 only)"
  fi
  if ! stage_had_failures "$_fb_before"; then
    finish_stage gst-utils
  fi
fi

# ---------------------------------------------------------------------------
# Stage: utils
# ---------------------------------------------------------------------------
if [[ "$PLATFORM" == x86 ]] && want_stage utils; then
  # This also covers --skip-deps and --resume. Merely installing new headers
  # does not replace the older VPI runtime supplied by binary artifacts.
  source "$SCRIPT_DIR/../scripts/lib_vpi_runtime.sh"
  ds_vpi_validate_x86_headers "${VPI_DIR-/opt/nvidia/vpi4}"
  ds_vpi_validate_x86_bundle "$DS_ROOT/lib" >/dev/null
fi
if begin_stage utils; then
  _fb_before=${#FAILED_BUILDS[@]}
  if [[ "$PLATFORM" == "x86" ]]; then
    build_3rdparty
  else
    echo "Skipping 3rdparty gst-nvunixfd/gst-v4l2/v4l2 on $PLATFORM (x86 only)"
  fi
  # The plain glob below is alphabetical, which puts some consumers ahead of the
  # leaf libraries they link against (nvdsinfer/nvdsinferserver need
  # libnvds_meta, libnvds_inferlogger, and libnvds_inferutils; nvds_rest_server
  # needs libnvds_stats; nvll_osd needs libnvds_utils; nvmsgbroker needs
  # libnvds_logger). Those libs used to be satisfied by the prebuilt artifacts;
  # now that they are built from source they must come first.
  # nvmultiobjecttracker also links libnvds_mqtt_proto. That adaptor lives
  # under nvds_msgapi (no top-level Makefile, so the glob skips it) and is
  # built again by the protocol-adaptor loop below; install it here first.
  # It only needs libnvds_logger, which the leaf loop installs. The tracker's
  # other DeepStream libs are either in that leaf loop (inferlogger,
  # inferutils) or in the prebuilt binaries (nvbufsurface, nvbufsurftransform,
  # libnvvpi). Within the glob, nvll_batch_jpeg_encode sorts before nvll_osd
  # and nvds_rest_server sorts before nvds_ymlparser, so those links are
  # already in order. ds3d stays after this glob so libnvds_infer_server exists
  # before its consumers.
  for leaf in nvdsmeta nvdsinfer_logger nvdsinferutils nvds_logger nvds_stats nvdsutils nvtx_helper; do
    dir="src/utils/$leaf"
    [[ -f "$dir/Makefile" ]] || continue
    if run_submake -C "$dir" "${MK[@]}"; then
      run_submake -C "$dir" "${MK[@]}" install || FAILED_BUILDS+=("$dir (install)")
    else
      FAILED_BUILDS+=("$dir")
    fi
  done

  dir=src/utils/nvds_msgapi/mqtt_protocol_adaptor
  if [[ -f "$dir/Makefile" ]]; then
    if run_submake -C "$dir" "${MK[@]}"; then
      run_submake -C "$dir" "${MK[@]}" install || FAILED_BUILDS+=("$dir (install)")
    else
      FAILED_BUILDS+=("$dir")
    fi
  fi

  for dir in src/utils/*/; do
    [[ -f "$dir/Makefile" ]] || continue
    # Nested ds3d components are built in the dedicated loop below so that
    # libnvds_3d_common is installed first and nvdsinferserver is already built.
    [[ "$(basename "$dir")" == "ds3d" ]] && continue
    # nvstreammux has no install target; skip install step for it
    if run_submake -C "$dir" "${MK[@]}"; then
      [[ "$(basename "$dir")" != "nvstreammux" ]] && \
        { run_submake -C "$dir" "${MK[@]}" install || FAILED_BUILDS+=("$dir (install)"); }
    else
      FAILED_BUILDS+=("$dir")
    fi
  done

  for dir in src/utils/nvds_msgapi/*/; do
    if [[ -f "$dir/Makefile" ]]; then
      if run_submake -C "$dir" "${MK[@]}"; then
        run_submake -C "$dir" "${MK[@]}" install || FAILED_BUILDS+=("$dir (install)")
      else
        FAILED_BUILDS+=("$dir")
      fi
    else
      for sub in "$dir"*/; do
        if [[ -f "$sub/Makefile" ]]; then
          if run_submake -C "$sub" "${MK[@]}"; then
            run_submake -C "$sub" "${MK[@]}" install || FAILED_BUILDS+=("$sub (install)")
          else
            FAILED_BUILDS+=("$sub")
          fi
        fi
      done
    fi
  done

  # DS3D: common / glprocess / realsense stub must install before consumers.
  for leaf in src/utils/ds3d/common src/utils/ds3d/glprocess src/utils/ds3d/stub/realsense; do
    [[ -f "$leaf/Makefile" ]] || continue
    if run_submake -C "$leaf" "${MK[@]}"; then
      run_submake -C "$leaf" "${MK[@]}" install || FAILED_BUILDS+=("$leaf (install)")
    else
      FAILED_BUILDS+=("$leaf")
    fi
  done

  for dir in src/utils/ds3d/*/; do
    if [[ -f "$dir/Makefile" ]]; then
      if run_submake -C "$dir" "${MK[@]}"; then
        run_submake -C "$dir" "${MK[@]}" install || FAILED_BUILDS+=("$dir (install)")
      else
        FAILED_BUILDS+=("$dir")
      fi
    else
      for sub in "$dir"*/; do
        if [[ -f "$sub/Makefile" ]]; then
          if run_submake -C "$sub" "${MK[@]}"; then
            run_submake -C "$sub" "${MK[@]}" install || FAILED_BUILDS+=("$sub (install)")
          else
            FAILED_BUILDS+=("$sub")
          fi
        fi
      done
    fi
  done

  # gst-nvdsinferbase links against nvdsinfer utils (-lnvds_infer,
  # -lnvds_inferlogger, …) so it must build after the utils stage.
  if [[ -f src/gst-utils/gst-nvdsinferbase/Makefile ]]; then
    echo "Building deferred gst-nvdsinferbase (depends on nvdsinfer utils)"
    if run_submake -C src/gst-utils/gst-nvdsinferbase "${MK[@]}"; then
      run_submake -C src/gst-utils/gst-nvdsinferbase "${MK[@]}" install \
        || FAILED_BUILDS+=("src/gst-utils/gst-nvdsinferbase (install)")
    else
      FAILED_BUILDS+=("src/gst-utils/gst-nvdsinferbase")
    fi
  fi

  if ! stage_had_failures "$_fb_before"; then
    finish_stage utils
  fi
fi

# ---------------------------------------------------------------------------
# Stage: gst-plugins
# ---------------------------------------------------------------------------
if begin_stage gst-plugins; then
  _fb_before=${#FAILED_BUILDS[@]}
  run_as_root mkdir -p "/opt/nvidia/deepstream/deepstream-${NVDS_VERSION}/lib/gst-plugins/"
  for dir in src/gst-plugins/*/; do
    plugin=$(basename "$dir")
    # Python plugin — no Makefile; install from its README.
    if [[ "$plugin" == "gst-nvdstextembedder" ]]; then
      echo "Skipping $plugin (Python plugin; see its README)"
      continue
    fi
    # Built last: depends on other gst-plugins (infer, tracker, osd, tiler, …).
    if [[ "$plugin" == "gst-nvdsudp" || "$plugin" == "gst-dsexample-cuda" || "$plugin" == "gst-nvdsbins" ]]; then
      if [[ "$plugin" == "gst-nvdsbins" ]]; then
        echo "Deferring $plugin (depends on other gst-plugins)"
      else
        echo "Skipping $plugin (see its README for build steps)"
      fi
      continue
    fi
    if [[ "$PLATFORM" != "x86" ]]; then
      case "$plugin" in
        gst-nvblender|gst-nvbufferpool|gst-nvbufsurfacewrite|gst-nvdsucx|gst-nvdsxfer)
          echo "Skipping $plugin on $PLATFORM (x86 only)"
          continue
          ;;
      esac
    fi
    if [[ "$PLATFORM" == "aarch64" ]]; then
      case "$plugin" in
        gst-nv3dsink|gst-nveglglessink)
          echo "Skipping $plugin on Jetson (provided by the L4T BSP)"
          continue
          ;;
      esac
    fi
    if run_submake -C "$dir" "${MK[@]}"; then
      run_submake -C "$dir" "${MK[@]}" install || FAILED_BUILDS+=("$dir (install)")
    else
      FAILED_BUILDS+=("$dir")
    fi
  done
  # Several plugins ship custom implementation/serialization libs in
  # subdirectories that their parent Makefile does not descend into
  # (the parent $(DEP) recursion rule is a no-op because $(DEP) is empty).
  # Build and install each one explicitly.
  for sublib_dir in \
    src/gst-plugins/gst-nvdspreprocess/nvdspreprocess_lib \
    src/gst-plugins/gst-nvdsmetautils/sei_serialization \
    src/gst-plugins/gst-nvdsmetautils/audio_metadata_serialization \
    src/gst-plugins/gst-nvdsmetautils/video_metadata_serialization \
    src/gst-plugins/gst-nvdspostprocess/postprocesslib_impl \
    src/gst-plugins/gst-nvdsvideotemplate/customlib_impl \
    src/gst-plugins/gst-nvdsvideotemplate/ds-sparse4d; do
    [[ -f "$sublib_dir/Makefile" ]] || continue
    if run_submake -C "$sublib_dir" "${MK[@]}"; then
      run_submake -C "$sublib_dir" "${MK[@]}" install || FAILED_BUILDS+=("$sublib_dir (install)")
    else
      FAILED_BUILDS+=("$sublib_dir")
    fi
  done
  # gst-nvdsbins links against sibling plugins (msgbroker, infer, tracker,
  # osd, tiler, …) so it must build after they are installed.
  if [[ -f src/gst-plugins/gst-nvdsbins/Makefile ]]; then
    if run_submake -C src/gst-plugins/gst-nvdsbins "${MK[@]}"; then
      run_submake -C src/gst-plugins/gst-nvdsbins "${MK[@]}" install || FAILED_BUILDS+=("src/gst-plugins/gst-nvdsbins (install)")
    else
      FAILED_BUILDS+=("src/gst-plugins/gst-nvdsbins")
    fi
  fi
  if ! stage_had_failures "$_fb_before"; then
    finish_stage gst-plugins
  fi
fi

# ---------------------------------------------------------------------------
# Stage: sample_apps
# ---------------------------------------------------------------------------
if begin_stage sample_apps; then
  _fb_before=${#FAILED_BUILDS[@]}
  run_as_root mkdir -p "/opt/nvidia/deepstream/deepstream-${NVDS_VERSION}/bin/"
  for dir in src/apps/sample_apps/*/; do
    app=$(basename "$dir")
    if [[ "$PLATFORM" != "x86" ]] && [[ "$app" == "deepstream-ucx-test" || "$app" == "deepstream-multigpu-nvlink-test" ]]; then
      echo "Skipping $app on $PLATFORM (x86 only)"
      continue
    fi
    if [[ "$PLATFORM" != "aarch64" ]] && [[ "$app" = "deepstream-ipc-test" ]]; then
      echo "Skipping $app on $PLATFORM (Jetson/aarch64 only)"
      continue
    fi
    if [[ "$PLATFORM" != "x86" ]] && [[ "$PLATFORM" != "sbsa" ]] && [[ "$app" = "deepstream-appsrc-cuda-test" ]]; then
      echo "Skipping $app on $PLATFORM (x86 and sbsa only)"
      continue
    fi
    if grep -q "^install:" "$dir/Makefile" 2>/dev/null; then
      if run_submake -C "$dir" "${MK[@]}"; then
        run_submake -C "$dir" "${MK[@]}" install || FAILED_BUILDS+=("$dir (install)")
      else
        FAILED_BUILDS+=("$dir")
      fi
    else
      # Triton* dirs build helper libs only; no install target
      run_user_make -C "$dir" "${MK[@]}" || FAILED_BUILDS+=("$dir")
    fi
  done
  # Nested custom libs that the sample_apps glob does not visit. Parent
  # Makefiles recurse into some of these, but install of the .so is not
  # always copied by the parent (e.g. action-recognition), so build and
  # install each one explicitly.
  for sublib_dir in \
    src/apps/sample_apps/deepstream-3d-action-recognition/custom_sequence_preprocess \
    src/apps/sample_apps/deepstream-lidar-inference-app/custom_preprocess_impl \
    src/apps/sample_apps/deepstream-lidar-inference-app/custom_postprocess_impl; do
    [[ -f "$sublib_dir/Makefile" ]] || continue
    if run_submake -C "$sublib_dir" "${MK[@]}"; then
      run_submake -C "$sublib_dir" "${MK[@]}" install || FAILED_BUILDS+=("$sublib_dir (install)")
    else
      FAILED_BUILDS+=("$sublib_dir")
    fi
  done
  if ! stage_had_failures "$_fb_before"; then
    finish_stage sample_apps
  fi
fi

# ---------------------------------------------------------------------------
# Stage: yolo (apt / eigen / Yolo custom lib)
# ---------------------------------------------------------------------------
if begin_stage yolo; then
  _fb_before=${#FAILED_BUILDS[@]}
  last_update=$(stat -c %Y /var/cache/apt/pkgcache.bin 2>/dev/null || echo 0)
  now=$(date +%s)
  if [[ $((now - last_update)) -gt 86400 ]]; then
    run_as_root apt update || true
  else
    echo "==> apt cache is fresh, skipping apt update"
  fi
  if ! dpkg -s libeigen3-dev >/dev/null 2>&1; then
    run_as_root apt install -y libeigen3-dev
  else
    echo "==> libeigen3-dev already installed"
  fi
  run_as_root ln -sf /usr/include/eigen3/Eigen /usr/include/Eigen
  run_user_make -C tools/yolo_deepstream/deepstream_yolo/nvdsinfer_custom_impl_Yolo/ "${MK[@]}" \
    || FAILED_BUILDS+=("tools/yolo_deepstream/deepstream_yolo/nvdsinfer_custom_impl_Yolo/")
  if ! stage_had_failures "$_fb_before"; then
    finish_stage yolo
  fi
fi

# ---------------------------------------------------------------------------
# Stage: tao_apps
# ---------------------------------------------------------------------------
if begin_stage tao_apps; then
  _fb_before=${#FAILED_BUILDS[@]}
  if git submodule status 2>/dev/null | grep -q '^-'; then
    git submodule update --init --recursive || true
  else
    echo "==> git submodules already initialized"
  fi
  run_submake -C src/apps/tao_apps "${MK[@]}" || FAILED_BUILDS+=("src/apps/tao_apps")
  if ! stage_had_failures "$_fb_before"; then
    finish_stage tao_apps
  fi
fi

# ---------------------------------------------------------------------------
# Stage: reference_apps
# ---------------------------------------------------------------------------
if begin_stage reference_apps; then
  _fb_before=${#FAILED_BUILDS[@]}
  RA_BIN_STAGE=/tmp/ds-reference-apps-bin
  DS_BIN=/opt/nvidia/deepstream/deepstream-${NVDS_VERSION}/bin
  mkdir -p "$RA_BIN_STAGE"
  # Directories that ship only configs/assets (no Makefile to build).
  REF_APPS_SKIP=(
    "deepstream-masktracker"
    "deepstream-tracker-3d-multi-view"
    "deepstream-tracker-3d"
    "deepstream-vllm-plugin"
    "pyservicemaker_sample_apps"
  )
  for dir in src/apps/reference_apps/*/; do
    app=$(basename "$dir")
    skip=0
    for s in "${REF_APPS_SKIP[@]}"; do
      if [[ "$app" = "$s" ]]; then skip=1; break; fi
    done
    if [[ "$skip" -eq 1 ]]; then
      echo "Skipping $app (config-only, no build required)"
      continue
    fi
    if [[ ! -f "$dir/Makefile" ]]; then
      echo "Skipping $app (no Makefile; see its README for build steps)"
      continue
    fi
    if grep -q "^install:" "$dir/Makefile" 2>/dev/null; then
      if run_submake -C "$dir" "${MK[@]}" BIN_DIR="$RA_BIN_STAGE"; then
        for bin in "$RA_BIN_STAGE"/deepstream-*; do
          [[ -f "$bin" ]] && [[ -x "$bin" ]] && run_as_root cp -v "$bin" "$DS_BIN/" || true
        done
      else
        FAILED_BUILDS+=("$dir")
      fi
    else
      run_user_make -C "$dir" "${MK[@]}" BIN_DIR="$RA_BIN_STAGE" || FAILED_BUILDS+=("$dir")
    fi
    rm -f "$RA_BIN_STAGE"/deepstream-*
  done
  rm -rf "$RA_BIN_STAGE"
  if ! stage_had_failures "$_fb_before"; then
    finish_stage reference_apps
  fi
fi

# ---------------------------------------------------------------------------
# Stage: service-maker
# ---------------------------------------------------------------------------
if begin_stage service-maker; then
  _fb_before=${#FAILED_BUILDS[@]}
  # The core library and its static helper archive must be built and installed
  # before anything that links against them: the engine (ds-launch) below, and
  # the modules and apps that resolve them via find_package().
  for dir in \
    src/service-maker/sources/core/src/gst/utils \
    src/service-maker/sources/core \
    src/service-maker/sources/engine; do
    if run_submake -C "$dir" "${MK[@]}"; then
      run_submake -C "$dir" "${MK[@]}" install || FAILED_BUILDS+=("$dir (install)")
    else
      FAILED_BUILDS+=("$dir")
    fi
  done

  SM_BIN_INSTALL=/opt/nvidia/deepstream/deepstream-${NVDS_VERSION}/bin
  for dir in src/service-maker/sources/apps/cpp/*/; do
    app=$(basename "$dir")
    # Drop a stale build dir whose cache was generated from a different source
    # path (e.g. the repo moved/renamed); otherwise cmake refuses to reconfigure.
    cache="$SM_APP_BUILD/$app/CMakeCache.txt"
    if [[ -f "$cache" ]] && ! grep -qxF "CMAKE_HOME_DIRECTORY:INTERNAL=$(cd "$dir" && pwd)" "$cache"; then
      rm -rf "$SM_APP_BUILD/$app"
    fi
    if ! "$CMAKE_BIN" -S "$dir" -B "$SM_APP_BUILD/$app" -DCMAKE_BUILD_TYPE=Release; then
      FAILED_BUILDS+=("$dir (cmake configure)")
      continue
    fi
    if ! "$CMAKE_BIN" --build "$SM_APP_BUILD/$app" -j"$JOBS"; then
      FAILED_BUILDS+=("$dir (cmake build)")
      continue
    fi
    for bin in "$SM_APP_BUILD/$app"/deepstream-*; do
      [[ -f "$bin" ]] && [[ -x "$bin" ]] || continue
      name=$(basename "$bin" | sed 's/^deepstream-/service-maker-/')
      run_as_root cp -v "$bin" "$SM_BIN_INSTALL/$name" \
        || FAILED_BUILDS+=("$dir (install $name)")
    done
  done

  SM_MODULES_INSTALL=/opt/nvidia/deepstream/deepstream-${NVDS_VERSION}/service-maker/modules
  run_as_root mkdir -p "$SM_MODULES_INSTALL"
  for dir in src/service-maker/sources/modules/*/; do
    mod=$(basename "$dir")
    # Not every module is a cmake target: modules/probe/ ships interpreted
    # Python probes, installed separately below. Skip anything without a
    # CMakeLists.txt rather than failing its configure step.
    [[ -f "$dir/CMakeLists.txt" ]] || continue
    # Drop a stale build dir whose cache was generated from a different source
    # path (e.g. the repo moved/renamed); otherwise cmake refuses to reconfigure.
    cache="$SM_MOD_BUILD/$mod/CMakeCache.txt"
    if [[ -f "$cache" ]] && ! grep -qxF "CMAKE_HOME_DIRECTORY:INTERNAL=$(cd "$dir" && pwd)" "$cache"; then
      rm -rf "$SM_MOD_BUILD/$mod"
    fi
    if ! "$CMAKE_BIN" -S "$dir" -B "$SM_MOD_BUILD/$mod" -DCMAKE_BUILD_TYPE=Release; then
      FAILED_BUILDS+=("$dir (cmake configure)")
      continue
    fi
    if ! "$CMAKE_BIN" --build "$SM_MOD_BUILD/$mod" -j"$JOBS"; then
      FAILED_BUILDS+=("$dir (cmake build)")
      continue
    fi
    run_as_root cp -v "$SM_MOD_BUILD/$mod/lib${mod}.so" "$SM_MODULES_INSTALL/" \
      || FAILED_BUILDS+=("$dir (install lib${mod}.so)")
  done

  # Python probe modules need no build step, but the sample apps add this
  # directory to sys.path to import them, so install them alongside the
  # compiled modules. package.sh stages service-maker/ from the install tree,
  # so this is what lands in the deb/tarball too.
  SM_PY_MODULES_SRC=src/service-maker/sources/modules/probe/python
  if [[ -d "$SM_PY_MODULES_SRC" ]]; then
    run_as_root mkdir -p "$SM_MODULES_INSTALL/python"
    run_as_root cp -v "$SM_PY_MODULES_SRC"/*.py "$SM_PY_MODULES_SRC"/README \
      "$SM_MODULES_INSTALL/python/" \
      || FAILED_BUILDS+=("$SM_PY_MODULES_SRC (install python probes)")
  fi

  # Build the pyservicemaker wheel last: its extension module links the core
  # library installed above. scripts/install.sh pip-installs the wheel from
  # SM_PYTHON_INSTALL, replacing the prebuilt one shipped by the artifacts stage.
  SM_PYTHON_INSTALL=/opt/nvidia/deepstream/deepstream-${NVDS_VERSION}/service-maker/python
  run_as_root mkdir -p "$SM_PYTHON_INSTALL"
  rm -rf "$SM_PYTHON_BUILD" && mkdir -p "$SM_PYTHON_BUILD"
  bash src/service-maker/sources/python/build.sh --output-dir "$SM_PYTHON_BUILD" || true
  # sources/python/build.sh does not set -e and ends in an echo, so it can exit 0
  # even when python -m build failed. Check for the wheel itself rather than
  # trusting the exit status, otherwise a build failure is misreported below as
  # an install failure.
  SM_WHEEL=$(ls "$SM_PYTHON_BUILD"/pyservicemaker-*.whl 2>/dev/null | head -1)
  if [[ -z "$SM_WHEEL" ]]; then
    FAILED_BUILDS+=("src/service-maker/sources/python (wheel build)")
  elif ! run_as_root cp -v "$SM_WHEEL" "$SM_PYTHON_INSTALL/"; then
    FAILED_BUILDS+=("src/service-maker/sources/python (install wheel)")
  else
    # Install the wheel for whoever invoked the build as well. scripts/install.sh
    # runs as root, so its pip install lands in the system dist-packages; a
    # pre-existing copy in the invoking user's site-packages takes precedence
    # over that and would silently keep stale bindings loaded.
    if ! python3 -m pip install --force-reinstall --break-system-packages \
         "$SM_WHEEL" >/dev/null 2>&1; then
      echo "    WARNING: could not pip-install the wheel for $(id -un);" >&2
      echo "             run: python3 -m pip install --force-reinstall \\" >&2
      echo "                  --break-system-packages $SM_PYTHON_INSTALL/$(basename "$SM_WHEEL")" >&2
    fi
  fi

  if ! stage_had_failures "$_fb_before"; then
    finish_stage service-maker
  fi
fi

echo ""
echo "==> Build log: $BUILD_LOG"

if [[ ${#FAILED_BUILDS[@]} -gt 0 ]]; then
  echo "==> Build completed with ${#FAILED_BUILDS[@]} failure(s):"
  for fb in "${FAILED_BUILDS[@]}"; do
    echo "    FAILED: $fb"
  done
  exit 1
fi

if [[ ${#ONLY_STAGES[@]} -gt 0 ]]; then
  echo "==> Scoped build (--only): skipping install.sh (run a full build to finalize system integration)"
  if [[ "$DO_PACKAGE" -eq 1 ]]; then
    echo "==> Scoped build (--only): skipping packaging (run a full build to package)"
  fi
  echo "==> Done (scoped build succeeded: ${ONLY_STAGES[*]})"
  exit 0
fi

finalize_install

if [[ "$DO_PACKAGE" -eq 1 ]]; then
  run_package
fi

cleanup_downloaded_assets

echo "==> Done (all builds succeeded; installed to $DS_ROOT)"
exit 0
