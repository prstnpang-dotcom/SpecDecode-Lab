# 定向本地环境复用核查

2026-11-28，B；只读元数据和文件清单，未 import torch、未运行 GPU、未复制或修改既有环境。未读取既有研究结果。

## 发现

- `C:\Users\LOCAL_USER\OneDrive\文档\ChatGPT\STAT Project\research\aris-runs\2026-11-27-gcfcp-pathmnist\reproduction\.venv`：Python 3.12.0；METADATA 为 torch **2.8.0+cu126**，torch/version.py 声明 CUDA 12.6，git `a1cb3cc05d46d198467bebbb6e8fba50a325d4e7`。
- 同目录 `.venv-cpu`：torch 2.8.0+cpu。
- uv 已展开缓存 `C:\Users\LOCAL_USER\AppData\Local\uv\cache\archive-v0\zw_VK3aixIrCZl6N`：torch 2.8.0+cu126 的 METADATA。另有 2.8.0+cpu 缓存；没找到 2.9.1 METADATA 或 wheel。
- `2026-11-04-five-paper-study\.venv` 是 Python 3.12.0、include-system-site-packages=true；本身未发现 torch dist-info，base `D:\tools\python\Lib\site-packages` 亦未发现。
- `D:\tools` 定向文件名搜索取得三个 GitHub 项目 venv 和 semi_research_venv；检查这些 site-packages 未发现 torch dist-info。`D:\tools\python_wheels` 当前只有 fastapi/pyarrow/uvicorn 子目录。
- 常见 `C:\Users\LOCAL_USER\.cache\huggingface`、Local pip cache 和 `D:\tools\AppDataMoved\uv\cache` 均不存在；没有因此宣称所有可能路径都无缓存。

## 范围和结论

搜索只覆盖指定 STAT Project、D:\tools 文件名，以及随后定位到的 Local uv cache；没有遍历整盘或全用户文档。现有 2.8.0 CUDA 环境不能作为冻结 2.9.1 的等价替代。即便考虑节省下载时间，也必须由 A 提出保留旧协议的变更、C 审查，且另做 CUDA/正确性检查；B 没有实施替换。

在本轮限定搜索范围内，没有可直接跳过 2.9.1 下载的精确匹配缓存。已将不同版本及缓存位置发 A/协调者，搜索停止。

## A 追加请求：2.8.0 的离线清单（非安装授权）

协调者/A 正考虑另立 v3.2 并交 C 审查，B 应请求提取上述 uv archive 的 METADATA、WHEEL、RECORD 到 `evidence/v3-sources/torch-2.8.0-cu126-*`。WHEEL tag 是 `cp312-cp312-win_amd64`。必要依赖为 filelock、typing-extensions>=4.10.0、sympy>=1.13.3、networkx、jinja2、fsspec，以及 Python>=3.12 时的 setuptools；opt-einsum/optree/pyyaml 记录为 extras。

对 RECORD 做路径/文件存在性检查：11512 项均存在，无绝对路径或 `..`；functorch 23、torch 11351、torchgen 131、dist-info 7；唯一无 hash 项为 RECORD 本身。含 hash 的记录字节合计 6587975446，故复制需约 6.588 GB 空间。清单在 `torch-2.8.0-record-inventory.json`。这未计算实际文件 hash，未证明原始 wheel 来源/文件未修改，也未运行任何 torch。实际复制、逐文件 hash、依赖完整性、CUDA smoke 和 token 正确性仍由 A 执行、C 核查。
