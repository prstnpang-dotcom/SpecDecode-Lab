# v3.2 运行时变更独立审查

2026-11-28，C。结论：**有条件通过**本地依赖复用方案，尚未通过关口2。

绑定提案 `docs/plans/2026-11-28-protocol-v3.2-runtime.md`，SHA256 `655a4b5db8e2cd72a4b4c60b9ee8ecbb6cd5ae15869a87f97c7a78e20e5ac52f`。原 v3/v3.1 不变；目前无 CUDA/模型生成、校准或观察性能数据。版本变化由下载障碍引起，不能宣称是性能优化。

独立核查：直接读取本机 uv 展开目录四个顶层包、WHEEL、entry_points 和 RECORD；项目 venv 的 `include-system-site-packages=false`；已安装固定 Transformers 的 dependency_versions_table.py 第73行要求 `torch>=2.6`。WHEEL 为 `cp312-cp312-win_amd64`。这些只支持候选兼容性，不证明 DLL 加载、CUDA 或生成正确。

| 问题 | 严重程度 | 位置 / 证据 | 影响 | 通过条件 |
|---|---|---|---|---|
| 运行时2.9.1变2.8.0 | MAJOR，变更可接受 | v3.2第7行；旧冻结2.9.1 | 内核和数值行为可能变，不可混称旧配置性能 | 修订版本锁定2.8.0+cu126，保留旧协议；后续配置、依赖清单与所有表格一致 |
| 展开缓存尚未逐文件验 hash | MAJOR，实施前后须核验 | evidence/v3-sources/torch-2.8.0-record-inventory.json：11512项、6587975446 hashed bytes，目前只是stat检查 | 文件存在不等于字节完整，部分复制可能DLL/算子缺失 | 用项目环境脚本验证RECORD内11511个有hash文件的size和sha256、拒绝越界路径与缺失；完整复制后目标再次核验，独立保存含RECORD的SHA清单 |
| 旧venv路径与启动器污染 | MAJOR，可避免 | uv缓存的 functorch/torch/torchgen/dist-info；entry_points.txt | 复制旧启动器可能仍引用旧解释器 | 优先复用干净uv展开目录；不得添加外部site-packages/PYTHONPATH；如复制控制台脚本须重建为项目解释器，否则注明未提供非项目所需torchrun接口 |
| 包依赖与实际导入未知 | MAJOR，待运行 | 项目venv和本地缓存 | 元数据版本下限不保证安装可用 | 项目venv `pip check`；实际import输出torch版本、CUDA编译版本、torch.__file__和依赖清单；路径必须位于项目 |
| CUDA及模型正确性未验证 | MAJOR，关口2仍未满足 | 暂无本轮真实运行结果 | 不能继承CP–FL项目运行或模型结果 | CUDA矩阵smoke、同冻结Pythia模型AR/k4/HF动态token一致、边界/重置/恢复；绑定新代码/config/manifest再审 |
| 本地RECORD的证据范围 | MINOR，披露要求 | 本地RECORD及METADATA | RECORD完整性并非从官方wheel下载链的真实性证明 | 清楚标为“既有本机缓存复用及内部完整性核验”，不声称已验证官方wheel SHA；不得复用旧科研结果 |

允许 A 在以上约束下实施复制和基础环境验证，成功后才进入模型正确性；不允许凭此次设计审查直接运行性能比较。只停止 A 自己的重复下载任务，并保留已下载片段；不触碰未知进程或原环境。

审查材料hash：METADATA `9f74189c32e4559c017fc61b429b2ba3adde1bfe9b67ec0a03e9f63ca3b5ffbb`；WHEEL `7d95b28fff3894ad1c03e64d0ac77085b265d0e4eba56931227127e36e2aad2b`；RECORD `a66bed6abfbe343d68bba2d137c469997b8fc1fb92b5974f205dff4c79b6743e`。
