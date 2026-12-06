# llama.cpp-for-hygon

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## 海光 DCU 适配

本 fork 为 `llama.cpp` 的 HIP 后端增加海光 DTK 兼容性。实测基于 `489b7443e`（`llama.cpp 1.1.1-dev`），使用 Ubuntu 22.04 x86_64、DTK 26.10 和海光 K500SM_AI（`gfx928`）运行 GGUF 模型。 [上游项目](https://github.com/ggml-org/llama.cpp)

### 适配内容

- **DTK 构建**。通过 `-DGGML_HIP_HYGON=ON` 启用兼容选项。DTK 26.10 的 CMake HIP 包报告版本 `5.2.26365`，该选项允许此工具链通过上游的 HIP 版本检查。
- **内核选择**。海光目标沿用 CDNA2 的分块布局，并禁用 AMD MFMA 路径。代码识别 `gfx926`、`gfx928`、`gfx936` 和 `gfx938`，本节的端到端实测覆盖 `gfx928`。
- **Softmax 编译**。包含 DTK 的 HIP cooperative groups 头文件时暂时隐藏 `__CUDA_ARCH__`，避免选中 CUDA 专用内联汇编。
- **RMS Norm 数值修复**。对宽度至少为 1,024 的输入使用 256 线程标量路径，解决 `gfx928` 上大工作组产生的 `NaN`。

### 构建 llama-cli

在 Linux x86_64 的仓库根目录运行。示例使用已拉取的 DTK 26.10 构建镜像及宿主机的 `/opt/hyhal`，将产物写入 `build-dtk2610/`。

```bash
image=harbor.sourcefind.cn:5443/hcu/admin/base/pytorch:2.12.0-ubuntu22.04-dtk26.10-py3.12-minimal
mkdir -p build-dtk2610

docker run --rm --pull=never --network=none --cpus=4 --memory=24g \
  --mount "type=bind,source=$PWD,target=/src/llama.cpp-for-hygon,readonly" \
  --mount "type=bind,source=$PWD/build-dtk2610,target=/lab/build-dtk2610" \
  --mount type=bind,source=/opt/hyhal,target=/opt/hyhal,readonly \
  --entrypoint /bin/bash "$image" -c '
    set -e
    export CMAKE_PREFIX_PATH="/opt/dtk/.hyhal:/opt/hyhal:/opt/dtk/hip:${CMAKE_PREFIX_PATH:-}"
    export OMP_NUM_THREADS=1
    cmake -G Ninja -S /src/llama.cpp-for-hygon -B /lab/build-dtk2610 \
      -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DGGML_HIP_HYGON=ON \
      -DAMDGPU_TARGETS=gfx928 -DCMAKE_HIP_ARCHITECTURES=gfx928 \
      -DCMAKE_HIP_COMPILER=/opt/dtk/llvm/bin/clang -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/dtk \
      -DGGML_HIP_GRAPHS=ON -DGGML_HIP_NO_VMM=ON -DGGML_NATIVE=OFF -DGGML_CCACHE=OFF \
      -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
    cmake --build /lab/build-dtk2610 --parallel 4 --target llama-cli
  '
```

### 在宿主机运行 Qwen3.8-27B

宿主机需安装海光驱动和 DTK 26.10。将模型路径改为本机 GGUF 文件，并按实际卡号设置 `HIP_VISIBLE_DEVICES`。实测选择空闲的物理 DCU3，在进程内显示为 `ROCm0`。

```bash
(
  set -e
  model=/path/to/Qwen3.8-27B-Q4_K_M.gguf
  bin="$PWD/build-dtk2610/bin"
  source /opt/dtk-26.10/env.sh
  export LD_LIBRARY_PATH="$bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  unset CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES GPU_DEVICE_ORDINAL
  export HIP_VISIBLE_DEVICES=3 OMP_NUM_THREADS=1 LC_ALL=C.UTF-8

  "$bin/llama-cli" --list-devices
  "$bin/llama-cli" -m "$model" --device ROCm0 -ngl all -sm none \
    -c 4096 -b 256 -ub 256 -t 4 -n 96 --jinja \
    --single-turn --simple-io --reasoning off --no-display-prompt \
    --seed 7 --temp 0 --log-verbosity 4 --perf \
    -p '请算出 37 加 58 的结果，用两句中文回答。第一句给结果，第二句说明计算过程。'
)
```

### 实测结果

2026 年 12 月 6 日，RMS Norm 的 12 项后端专项测试全部通过。Qwen3.8-27B Q4_K_M 在 4,096 token 上下文配置下将 65/65 层卸载到单张 K500SM_AI，正确回答 `37 + 58 = 95`，并给出计算过程。本次输入 42 token、生成 67 token，提示处理速度为 75.55 token/s，生成速度为 25.40 token/s，显存采样峰值为 18.22 GiB。 [实测 GGUF 文件](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF/blob/main/Qwen3.8-27B-Q4_K_M.gguf)


## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
