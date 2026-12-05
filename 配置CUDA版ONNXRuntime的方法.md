# CUDA 版 ONNX Runtime 配置（最终采用方案）

> 结论：**不编译 ONNX Runtime**。直接使用 PyPI `onnxruntime-gpu==1.32.0` wheel 里的
> split-provider 库（CUDA 13 + sm_120），配合 1.33 源码头（`ORT_API_VERSION` 改成 32），
> 用 `stepC/gpu_install.sh` 安装到仓库 `third_party/onnxruntime/`；运行时只补 cuDNN 路径。
> 本文只记录最后落地并验证通过的这条路。

## 1. 环境与产物

| 项 | 值 |
|---|---|
| GPU | RTX 5070Ti Laptop（sm_120），驱动 580.178.04 |
| CUDA | 13.0（`/usr/local/cuda`，运行库已在 `/etc/ld.so.conf.d/cuda-13-0.conf`） |
| cuDNN | 9.24.0.43（pip `nvidia-cudnn-cu13`） |
| ONNX Runtime | 1.32.0（`onnxruntime-gpu` wheel，CUDA 13，含 sm_120 SASS） |
| 头文件 | ONNX Runtime 1.33 源码，`ORT_API_VERSION` 由 33 改为 **32** |
| 效果 | 推理从 CPU 回到 GPU；实测约 30 → 43 fps |

`stepC/gpu/` 里已经放好最终使用的三件套，不需要再编译：

```
stepC/gpu/
├── include/                       # ORT 1.33 头文件（ORT_API_VERSION=32）
│   └── onnxruntime_ep_c_api.h     # 关键：有它才走 split-provider 分支
├── lib/
│   ├── libonnxruntime.so -> libonnxruntime.so.1 -> libonnxruntime.so.1.32.0
│   ├── libonnxruntime_providers_cuda.so      # CUDA EP（约 269 MB）
│   └── libonnxruntime_providers_shared.so
└── cudnn/
    └── libcudnn.so -> …/nvidia/cudnn/lib/libcudnn.so.9   # 无版本号 shim
```

> 为什么头文件是 1.33、库是 1.32：1.32 的核心库只接受 `ORT_API_VERSION ≤ 32`，
> 而 1.33 头文件里写的是 33；只在头文件里改这一处即可，ABI 其余部分兼容。

## 2. 安装（三步）

> 仓库需可写。下面假设仓库在 `/home/mm/RMStage2/HNU_RM_Vision`，工具在 `/home/mm/dsh/stepC`。

### 2.1 先把源码部署进仓库

```bash
bash /home/mm/dsh/stepC/deploy.sh /home/mm/RMStage2/HNU_RM_Vision
```

这一步与 GPU 无关，但 `lesson03_detection.cpp` 里的 CUDA 分支必须先进仓库。

### 2.2 用脚本替换 `third_party/onnxruntime`

```bash
bash /home/mm/dsh/stepC/gpu_install.sh /home/mm/RMStage2/HNU_RM_Vision
```

脚本只做两件事：

1. 把旧的 `third_party/onnxruntime/` 备份成 `third_party/onnxruntime_cpu_bak_<时间戳>`；
2. 把 `stepC/gpu/include` 与 `stepC/gpu/lib` 复制过去（`cp -a`，保留 `.so` 的软链）。

安装后仓库里应是：

```bash
ls -l third_party/onnxruntime/lib
# libonnxruntime.so -> libonnxruntime.so.1
# libonnxruntime.so.1 -> libonnxruntime.so.1.32.0
# libonnxruntime.so.1.32.0
# libonnxruntime_providers_cuda.so
# libonnxruntime_providers_shared.so
```

### 2.3 安装 cuDNN 9 并提供无版本号名字

```bash
pip install nvidia-cudnn-cu13==9.24.0.43

CUDNN_LIB=/home/mm/.local/lib/python3.10/site-packages/nvidia/cudnn/lib
ln -sf libcudnn.so.9 "$CUDNN_LIB/libcudnn.so"
```

如果不想动 pip 目录，也可以直接用仓库里现成的 shim：

```bash
# stepC/gpu/cudnn/libcudnn.so -> …/nvidia/cudnn/lib/libcudnn.so.9
# 启动脚本已经把 stepC/gpu/cudnn 加进 LD_LIBRARY_PATH
```

> 这个 shim 指向的是**本机** pip 路径；换用户/换机器时用上面的 `ln -sf` 重建，
> 或确保 pip 的 cuDNN 目录在 `LD_LIBRARY_PATH`（`run_training_gpu.sh` 已包含）。

> 为什么需要 `libcudnn.so`：pip 包只提供带版本的 `libcudnn.so.9`，
> 而 ORT 的 CUDA provider 会按无版本名加载；补一个软链最省事。
>
> CUDA 13 的 `libcudart/libcublas/libcurand` 已经进 `ldconfig`，**不需要**再写进
> `LD_LIBRARY_PATH`；只有 pip 装的 cuDNN 不在系统路径里。

## 3. 代码侧（已包含在 deploy 的 lesson03 里）

开关在 `include/tuning.hpp`：

```cpp
bool det_use_cuda{true};   // true = 优先 CUDA EP，失败自动回退 CPU
```

`lesson03_detection.cpp` 的会话创建分两条路，靠头文件是否存在自动选择：

```cpp
#if __has_include(<onnxruntime_ep_c_api.h>)   // 1.22+（本方案走这里）
  env->RegisterExecutionProviderLibrary(
      "CUDA", "libonnxruntime_providers_cuda.so");   // ★ 只给文件名

  for (const auto &dev : env->GetEpDevices())
  {
    if (std::string(dev.EpName()).find("CUDA") != std::string::npos)
    {
      std::vector<Ort::ConstEpDevice> epd{dev};
      std::unordered_map<std::string, std::string> no_opts;
      opts.AppendExecutionProvider_V2(*env, epd, no_opts);
      cuda_added = true;
      break;
    }
  }
#else                                        // 旧 1.20 CPU 头文件
  opts.AppendExecutionProvider("CUDA", {{"device_id", "0"}});
#endif
```

要点：

1. **provider 路径只写文件名**。ORT 会以核心库所在目录为基准拼接；
   传 `third_party/…/libonnxruntime_providers_cuda.so` 会被拼成
   `<libdir>/third_party/…`，加载失败。
2. `AppendExecutionProvider_V2` 不要再传 `device_id`；设备 id 已由 `EpDevice` 携带，
   重复传会报 `ep.cuda.device_id already exists`。空配置也要给具名变量，
   否则重载解析有歧义。
3. `Ort::Session` 创建失败时，若曾加过 CUDA，会打印原因并用纯 CPU 重建会话；
   整个流程不会因为没显卡而崩。
4. 旧 CPU 包（没有 `onnxruntime_ep_c_api.h`）走 `#else` 分支，编译/运行不受影响。

## 4. 编译

GPU 包只是替换了 `third_party/onnxruntime`，CMake 链接的仍是
`third_party/onnxruntime/lib/libonnxruntime.so`，**不需要改 CMakeLists**。

```bash
cd /home/mm/RMStage2/HNU_RM_Vision
source /opt/ros/humble/setup.bash
source simulation/install_interfaces/setup.bash

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
```

CMake 已给 `training` 设置 `BUILD_RPATH=${ONNXRUNTIME_ROOT}/lib`，
所以运行时能找到 `libonnxruntime.so.1.32.0`，不需要把 `gpu/lib` 写进 `LD_LIBRARY_PATH`。

> 如果之前用旧 CPU 包配置过，换包后重新跑一次 `cmake -S …`（或删 build 重来），
> 确保 lesson03 按新头文件重编译。

## 5. 运行

用带 cuDNN 路径的启动脚本：

```bash
bash /home/mm/dsh/stepC/run_training_gpu.sh /home/mm/RMStage2/HNU_RM_Vision
```

脚本关键内容：

```bash
source /opt/ros/humble/setup.bash
source simulation/install_interfaces/setup.bash
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-89}

export LD_LIBRARY_PATH="\
/home/mm/.local/lib/python3.10/site-packages/nvidia/cudnn/lib:\
/home/mm/dsh/stepC/gpu/cudnn:\
${LD_LIBRARY_PATH:-}"

exec ./build/training configs/simulation.yaml
```

只加了两条 cuDNN 路径：

- pip 的 cuDNN 9 目录；
- `stepC/gpu/cudnn` 里的 `libcudnn.so` shim（双保险）。

CUDA 13 库走 `ldconfig`，ORT 核心库走二进制 RPATH，都不在这里。

## 6. 验证

```bash
# 1) 驱动/显卡
nvidia-smi

# 2) provider 的 CUDA 依赖是否解析（cudart/cublas/curand）
ldd third_party/onnxruntime/lib/libonnxruntime_providers_cuda.so \
  | grep -E "cudart|cublas|curand"
#    注：cuDNN 是运行时 dlopen，不会出现在 ldd/DT_NEEDED 里，用第 3 步检查。

# 3) cuDNN 一键自检（软链、dlopen、进程环境、ldconfig）
bash /home/mm/dsh/stepC/check_cudnn.sh
#    或手动：
#    CUDNN_LIB=/home/mm/.local/lib/python3.10/site-packages/nvidia/cudnn/lib
#    LD_LIBRARY_PATH="$CUDNN_LIB" python3 -c "import ctypes; ctypes.CDLL('libcudnn.so')"

# 4) 启动日志
#    成功： [det] CUDA EP 生效（device_id=0, model=models/xxx.onnx）
#    没显卡：[det] 未发现 CUDA 设备（驱动/显卡？），回退 CPU
#    缺库： [det] CUDA 初始化失败（…），回退 CPU
```

最终结果：日志出现 `[det] CUDA EP 生效`，帧率约 **43 fps**（CPU 约 30 fps）。
GPU 只影响检测推理速度，跟踪/弹道/开火参数不变。

## 7. 回退到 CPU 包

```bash
cd /home/mm/RMStage2/HNU_RM_Vision

# 恢复 gpu_install.sh 的旧包（有多次安装时取最新备份）
BAK=$(ls -d third_party/onnxruntime_cpu_bak_* | tail -1)
rm -rf third_party/onnxruntime
mv "$BAK" third_party/onnxruntime

# 然后重新 configure + build
```

如果只是想临时禁用 GPU，把 `include/tuning.hpp` 的 `det_use_cuda` 改成 `false`，
代码会自动走 CPU 会话（不需要换库）。

## 8. 关键坑（本方案相关）

| # | 现象 | 原因/处理 |
|---|---|---|
| 1 | `Failed to load library …providers_cuda.so` | 注册时只写文件名；ORT 会拼核心库目录 |
| 2 | 启动即报 API 版本不符 | 头文件 1.33 的 `ORT_API_VERSION` 要改成 **32**（本包已改） |
| 3 | `libcudnn.so: cannot open` | pip 只有 `libcudnn.so.9`，补无版本号软链或加 shim 目录 |
| 4 | `ep.cuda.device_id already exists` 警告 | `AppendExecutionProvider_V2` 不要再传 `device_id` |
| 5 | 编译找不到 `onnxruntime_ep_c_api.h` | 说明用的是旧 CPU 头文件；`gpu_install.sh` 后重新 configure |
| 6 | GPU 没生效但程序正常 | 看 `[det]` 日志：未发现设备/初始化失败都会自动回退 CPU |
