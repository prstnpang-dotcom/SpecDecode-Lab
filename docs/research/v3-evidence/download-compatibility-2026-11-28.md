# 受限下载兼容性核查

日期：2026-11-28；B 执行。范围：现有冻结 Windows CPython 3.12 / torch 2.9.1 cu126 wheel 的下载渠道，不变更依赖版本，不运行 GPU，不重复下载 wheel body。

## 已取得的网络证据

使用项目 `.venv/Scripts/python.exe` 的 urllib，仅请求两个小索引页面和三个 HEAD（12–15 秒超时）；没有下载 wheel 内容。三个请求均成功，未重定向到其他 URL。

共同 wheel 路径：`/whl/cu126/torch-2.9.1%2Bcu126-cp312-cp312-win_amd64.whl`。

| 渠道 | HEAD | Server | Content-Length | Accept-Ranges |
|---|---|---|---:|---|
| `https://download.pytorch.org` + 上述路径 | 200，原 URL | AmazonS3 | 2584508946 | bytes |
| `https://download-r2.pytorch.org` + 上述路径 | 200，原 URL | cloudflare | 2584508946 | bytes |
| `https://mirrors.nju.edu.cn/pytorch` + 上述路径 | 200，原 URL | nginx | 2584508946 | bytes |

[官方索引](https://download.pytorch.org/whl/cu126/torch/) 给出的目标 wheel 链接指向 R2，固定 SHA256：

`f2f1c68c7957ed8b6b56fc450482eb3fa53947fb74838b03834a1760451cf60f`

[南京大学镜像索引](https://mirrors.nju.edu.cn/pytorch/whl/cu126/torch/) 对同一 wheel 给出的 SHA256 与官方完全一致。该一致性只是索引声明一致，不能代替实际完整文件哈希；不根据同大小即判定字节等价。

## 给 A 的建议和限制

1. 首先由 A 在盘点/停止其自己发起的重复下载后，对官方 `download.pytorch.org` 的 AmazonS3 路径做小范围试速。这次实测它没有重定向到卡慢的 R2，具备排查 CDN 差异的价值；B 未测速，不能保证更快。
2. 若官方两路确实慢，可把大学镜像作为候选；安装前必须完整文件 SHA256 等于上述官方值，否则拒绝安装。保留原始来源、range 响应、长度和 hash。没有必要降低版本来绕开协议。
3. A 的分段脚本 `read(1MiB)` 完成后才写磁盘，因此“零字节文件”不一定证明网络完全无传输，也可能在等待首块；这只是源码层诊断假设，未证明该次卡顿的原因。A 可用单连接/较小读取粒度定位，B 不修改实现。
4. Range 恢复要核对 status206 与 Content-Range；最终哈希是完整等价的必要门槛。只检查 `Accept-Ranges` 头不是已经完成恢复下载的证据。
5. 在常见 C 盘 pip Cache 位置未取得可用缓存列表；A 已查过 D 盘既有 wheel/环境。没有全盘搜索用户文件，也不声称本机任意位置均无缓存。

实际小块吞吐、采用渠道、最终下载成功与安装由 A 的运行日志证明。本页不是性能实验或 C 审查结论。关键发现已直接发 A 和协调者；B 完成受限核查后待命。
