# 固定权重与最后一轮镜像元数据

日期：2026-11-28，B。仅元数据和 HEAD；没有读取 wheel/权重 body，没有启动重复大下载。本轮限定五分钟内，完成后不继续扩张镜像搜索。

## 固定模型：均有 safetensors，无需重复 bin

| 模型与固定 revision | 文件 | 字节数 | HF 官方 LFS SHA256 |
|---|---|---:|---|
| EleutherAI/pythia-1.4b @ `fedc38a16eea3bd36a96b906d78d11d2ce18ed79` | model.safetensors | 2930002184 | `ad4388632e922d0c58c23cb315292d516deb70af0573f9c1543ce84158bff59c` |
| EleutherAI/pythia-160m @ `50f5173d932e8e61f858120bcb800b97af589f46` | model.safetensors | 374998696 | `29d2e457a664e41c12c735f20a36dc0956a665f614a54ce5db21a32e75965270` |

总计 3305000880 bytes，约 3.305 GB（十进制）。API 返回 revision 与冻结值一致：

- [1.4b 官方元数据](https://huggingface.co/api/models/EleutherAI/pythia-1.4b/revision/fedc38a16eea3bd36a96b906d78d11d2ce18ed79?blobs=true)
- [160m 官方元数据](https://huggingface.co/api/models/EleutherAI/pythia-160m/revision/50f5173d932e8e61f858120bcb800b97af589f46?blobs=true)

本地原始相关记录：`evidence/v3-sources/pythia-weight-metadata.json`，也保留 bin 元数据以区分文件；不要把同一模型的两种格式都下载。运行仍需固定 revision 并明确使用 safetensors，安装/下载和完整 hash 校验由 A 负责。

## 另外两个 torch 候选镜像

官方固定 SHA256 仍为 `f2f1c68c7957ed8b6b56fc450482eb3fa53947fb74838b03834a1760451cf60f`。

- [SJTU 精确 wheel](https://mirror.sjtu.edu.cn/pytorch-wheels/cu126/torch-2.9.1%2Bcu126-cp312-cp312-win_amd64.whl)：HEAD 跟随到 SJTU 自身 `s3.jcloud.sjtu.edu.cn`，200，2584508946 bytes，Accept-Ranges bytes。[SJTU 索引](https://mirror.sjtu.edu.cn/pytorch-wheels/cu126/torch/) 对该 wheel 的 SHA 与官方一致。[镜像说明](https://mirror.sjtu.edu.cn/docs/pytorch-wheels) 说明其为官方预编译 wheel 镜像。
- [Aliyun 精确 wheel](https://mirrors.aliyun.com/pytorch-wheels/cu126/torch-2.9.1%2Bcu126-cp312-cp312-win_amd64.whl)：HEAD 200，2584508946 bytes，Accept-Ranges bytes；未取得独立镜像 hash，必须以官方 hash 验证完整下载。

保留 HEAD/索引数据于 `evidence/v3-sources/extra-mirror-head-metadata.json`。B 未对任一渠道测速，不承诺速度优势。A 可选择一个做限时小块测试；同大小或索引一致均不能取代最终 SHA 验证。不同下载渠道不改变模型/软件协议，但完整字节不匹配必须拒绝使用。

若所有实测速率仍约 0.4 MB/s，带宽就是当前实际约束；约 2.58 GB 的 torch 与约 3.305 GB 权重需数小时级传输。该估算不是已测完成时间，也不构成 GPU 容量不足或购买云资源的依据。
