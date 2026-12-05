# GPU 版 onnxruntime 的运行时路径（source 本文件，或把下面两行追加到仓库 env.sh 末尾）
# 说明：
#   - CUDA 13 的 libcudart/libcublas/libcurand **已在 ldconfig**（/etc/ld.so.conf.d/cuda-13-0.conf），
#     不需要再写 LD_LIBRARY_PATH；
#   - 只有 cuDNN 9 不在 ldconfig（pip 装到 ~/.local），所以这里只补 cuDNN 的 lib 目录。
export LD_LIBRARY_PATH="/home/mm/.local/lib/python3.10/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"
