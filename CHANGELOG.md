# Unreleased

## Service Maker

- Object labels now truncate at a complete UTF-8 character within the 127-byte
  limit, keeping long labels readable through the Python API.
- Fixed a race in Python `MediaExtractor.append()` that could crash the
  application or miss the end of a chunk when frames or completion events
  arrived before the source ID was assigned.

## Inference Builder MCP server: Docker arguments

- The Docker tools (`docker_run_image`, `build_docker_image`,
  `docker_stop_container`, `docker_fetch_log`) now validate image references,
  container names, environment variable names and the model mount path, and
  pass `--` before positional operands, so a tool argument can no longer be
  interpreted as a Docker option. `cmd` is still passed to the container
  unchanged.

## Service Maker Python buffers

- `Buffer(data)` now copies Python `bytes` and NumPy `uint8` arrays, including
  strided views, in C order. A zero-length payload keeps the feed open.
  Return `Buffer()` to signal end of stream.
- Unsupported inputs, including arrays with other element types, raise
  `TypeError`. If `BufferProvider.generate()` raises an exception, is missing
  or returns a value other than a `Buffer`, Service Maker reports the error
  through `sys.unraisablehook` and ends that feed.


## Inference Builder MCP server: session workspaces

- Session ids are validated before they name a workspace directory. On the
  legacy SSE transport the server-issued session id is used instead of the
  client's `mcp-session-id` header, and a session's workspace is removed when
  its SSE connection closes, so its files
  are no longer downloadable afterwards.

## TensorRT 11 upgrade preparation

- Align source/API/compiler and build/package defaults with DeepStream 9.2.1,
  preserving the `deepstream-9.2` install family and existing release-asset pins.
- Add TensorRT 11 model-declared precision handling to inference, tracking,
  vision encoding and Sparse4D while retaining guarded legacy API paths.
- Add post-install ModelOpt mixed-precision preparation and a build-only SDK
  engine builder. Original model filenames are retained with `fp32_` backups;
  model conversion is not performed during packaging or inference.
- Allow packaging a complete prebuilt SDK runtime with public sources through
  `build/build.sh --package-from`, including platform-specific metadata and
  safeguards against destructive staging paths.
- Harden Service Maker wheel publication and add focused upgrade/packaging tests.

These changes are upgrade preparation, not completed release qualification.
Full source-build, source4 and non-x86 runtime validation remain pending.

## Video decoder fixes

- `nvv4l2decoder` now restarts the decoder when a new H.264/H.265 sequence keeps
  the resolution but needs a larger DPB, instead of decoding it with the smaller
  buffers of the first sequence ([#133](https://github.com/NVIDIA/DeepStream/issues/133)).

## Inference Builder MCP server: safer defaults

- **Behavior change:** `prepare_model_repository` rejects `post_script` unless
  the server is started with `--allow-post-script` (`MCP_ALLOW_POST_SCRIPT=1`).
- **Behavior change:** SSE mode binds `127.0.0.1` by default (also in
  `server_manager.sh`). Binding a non-loopback address without an API key is
  refused unless `--allow-unauthenticated` (`MCP_ALLOW_UNAUTHENTICATED=1`) is
  given.
- A loopback bind also rejects requests whose `Host`/`Origin` is not a loopback
  name (DNS-rebinding protection).
- Model names, `configs` filenames, NGC `path`/`version`, Hugging Face `path`
  and the generate log name are checked so they cannot resolve outside their
  directories.
- The shared model repository is mounted read-only (`:ro`) into containers.

## Service Maker probe startup

- A probe attached before `start()` receives buffers that flow while the
  pipeline is going to `PLAYING`, including those that arrive before the main
  loop runs. The paused preroll created for an initial `seek()` is not passed
  to the handler, because the flushing seek discards it. `prepare()` stays
  paused, so that preroll is not passed to the handler either. The buffer
  itself still continues downstream.

## Service Maker Python probes

- Service Maker now reports exceptions from Python buffer and batch metadata
  probes through `sys.unraisablehook` and passes the buffer downstream.
  Metadata edits made before an exception remain visible. Returning `False`
  from `BufferOperator.handle_buffer` still drops the buffer.

## MV3DT SCOUT and WILDTRACK samples

- Add SCOUT and WILDTRACK multi-view tracking samples to the MV3DT reference app.
  The datasets are generated from the official EPFL downloads with
  `scripts/setup_datasets.sh`, the recorded detections are replayed for
  repeatable results, and results are evaluated with pinned TrackEval.
- Reorganize the MV3DT configuration templates into per-detector profiles with a
  shared `common/` folder.

## Service Maker feeder shutdown

- Freeing a Python pipeline now lets a blocked buffer provider finish without
  deadlocking. The feeder discards data and end-of-stream notifications returned
  during shutdown and preserves the 9.2 C++ layout for existing feeder plugins.

# DeepStream 9.2.0 (19 October 2026)

## Source availability

- Added source for the following DeepStream components, previously shipped
  only as prebuilt binaries:

  | Component | Description |
  |---|---|
  | `gst-nvdsvisionencoder-c` (`nvdsvisionencoder`) | C plugin that generates ReID embeddings for tracked objects (TensorRT; Triton client optional) and attaches `NVDS_TRACKER_OBJ_REID_META`. |
  | `gst-nvdstextembedder` (`nvdstextembedder`) | Python plugin that generates DFN5B-CLIP text embeddings for use with `nvdsvisionencoder`. Not compiled by `build/build.sh`. |
  | `ds-sparse4d` (via `gst-nvdsvideotemplate`) | Sparse4D multi-camera 3D detection and tracking custom lib (`libnvdsgst_sparse4d.so`). Requires PyTorch 2.9.0+cu130. |
  | `nvmultiobjecttracker` | Low-level multi-object tracker library (`libnvds_nvmultiobjecttracker.so`) loaded by `gst-nvtracker`. Built by `build/build.sh` in the `utils` stage. VPI headers are already present in the DS 9.2 build image; bare-metal x86 builds outside the image require the `vpi4-dev` package (see [build/BUILD.md](build/BUILD.md)). |

  For details, see [src/gst-plugins/README.md](src/gst-plugins/README.md).

- Added in-tree source for the V4L2 and unixfd GStreamer plugins
  (`gst-v4l2`, `gst-nvunixfd`) under `src/3rdparty`, with build instructions in
  their READMEs. These plugins are no longer shipped in the binaries packages.

## New Features

- Contributions are now accepted through pull requests to the `develop` branch.
  Read [CONTRIBUTING.md](CONTRIBUTING.md) and the
  [pull request guidelines](PULL_REQUEST_GUIDELINES.md) for the required full
  build, source4 sanity test, and DCO sign-off.

- Added a Python probe authoring framework for Service Maker: reusable Python
  probe modules (`add_message_meta_probe`, `measure_fps_probe`,
  `kitti_dump_probe`) plus flow-API and pipeline-API
  `deepstream_python_probe_app` sample apps. See
  [src/service-maker/sources/modules/probe/python](src/service-maker/sources/modules/probe/python).

- Added wheel packaging for DeepStream Libraries: run
  `bash build/build.sh --deepstream-libraries-wheel=artifacts` to build
  `deepstream_libraries-<ver>-cp312-cp312-linux_x86_64.whl` locally. See
  [deepstream_libraries/build/README.md](deepstream_libraries/build/README.md).

- The build and install scripts (`build/build.sh`, `build/package.sh`,
  `scripts/install.sh`, `scripts/install_artifacts.sh`,
  `scripts/install_opensource_deps.sh`, `scripts/uninstall.sh`) now require
  `NVDS_VERSION` to be a full `MAJOR.MINOR.PATCH` value (e.g. `9.2.0`)
  instead of `MAJOR.MINOR`.

- Added agent skills under [skills/](skills/README.md) for common DeepStream
  workflows, including building the compute stack, importing vision models,
  generating pipeline configs, and setting up DeepStream on WSL.

- Added a public SBSA docker build recipe under `deepstream_dockers/`, and
  published the full DeepStream 9.2.0 SBSA SDK tarball (`deepstream_sdk_v9.2.0_sbsa.tbz2`) as a
  release asset.

## Platform Support

- Added IGX Thor (aarch64) support: IGX-SW 2.0 GA, CUDA 13.0, TensorRT
  10.13.x, GPU driver 580.00. Set `CUDA_VER=13.0` when building for IGX Thor;
  other platforms keep the default of `13.2`.

____

# DeepStream 9.1.1

## Source availability

- Added source for the following DeepStream components, previously shipped
  only as prebuilt binaries:

  | gst-plugins | apps | utils |
  |---|---|---|
  | `gst-nvblender` | `back-to-back-detectors` | `nvcudaimage` |
  | `gst-nvbufsurfacewrite` | `deepstream-blend` | `nvdewarper` |
  | `gst-nvdsinferbase` | `deepstream-kitti-overlay` | `nvds_stats` |
  | | `perf-demo` | `nvdsinfer_logger` |

  For details, see [src/gst-plugins/README.md](src/gst-plugins/README.md).

____

# DeepStream 9.1 (14 July 2026)

## New Features

- Refer DeepStream-9.1 SDK supported new features at https://docs.nvidia.com/deepstream/9.2/text/DS_Release_notes#whats-new
- VLM support (Cosmos Reason 2) via the vLLM Plugin — a GStreamer plugin that integrates Vision-Language Models using vLLM for real-time video understanding. See the [DeepStream vLLM Plugin README](https://github.com/NVIDIA/DeepStream/tree/main/src/apps/reference_apps#deepstream-vllm-plugin-readme) for setup and usage.

____

# DeepStream 9.0 (24 March 2026)

## New Features

- Refer DeepStream-9.0 SDK supported new features at https://docs.nvidia.com/deepstream/9.2/text/DS_Release_notes#whats-new

____
