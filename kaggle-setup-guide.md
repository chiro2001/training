# Kaggle GPU 远程开发环境

## 一键启动

```bash
cd /home/chiro/projects/infer/learning
./kaggle-start.sh          # 启动 Kaggle 并打开浏览器日志页
# ... 从浏览器复制 Token ...
./kaggle-start.sh -t <token>   # 连上 Kaggle
```

脚本做完后会自动 SSH 进去。如果 PATH 不对执行 `source /root/.bashrc` 即可。

---

## 环境概况

| 项目 | 详情 |
|------|------|
| GPU | 2x Tesla T4，各 15GB 显存 |
| 周配额 | 30 小时（周日 UTC 重置） |
| 会话上限 | 12 小时 |
| RAM | 29 GB / 4 核 CPU |
| 存储 | `/kaggle/working` 20GB 持久 |
| PyTorch | 2.10.0+cu128 |
| CUDA | 13.0 / Driver 580.159.04 |

---

## 前置条件（已配置，仅供参考）

### 本地

| 项 | 位置 |
|----|------|
| zrok CLI | `/usr/local/bin/zrok2` (v2.0.4) |
| Kaggle CLI | `pip install kaggle` |
| SSH 私钥 | `~/.ssh/kaggle_rsa` |
| SSH config | `~/.ssh/config` 含 Host Kaggle |
| 启动脚本 | `learning/kaggle-start.sh` |
| Kernel 配置 | `learning/kaggle-kernel/` |

### 远程

| 项 | 详情 |
|----|------|
| SSH 公钥 | `https://raw.githubusercontent.com/chiro2001/training/master/kaggle_rsa.pub` |
| Zrok Token | `pqZePxDIGhUm`（写入 `kaggle-kernel/training.ipynb`） |
| Kaggle Notebook | `chiro2001/training` |
| GPU 指定 | `--accelerator NvidiaTeslaT4` |

---

## 手动流程（没有脚本时）

### 1. 启动 Kaggle Notebook

```bash
kaggle kernels push -p /home/chiro/projects/infer/learning/kaggle-kernel --accelerator NvidiaTeslaT4
```

### 2. 获取 Token

打开 [https://www.kaggle.com/code/chiro2001/training](https://www.kaggle.com/code/chiro2001/training)

→ 左侧点 **Logs** → 找到类似 `zrok access private xxxxxxxxxxxx` → 复制 Token。

> **注意**：Kaggle 公开 API 不提供运行中 kernel 的日志。只能从浏览器 Web 页面获取。等约 60-90 秒 setup 完成后 Token 会出现。

### 3. 建立 zrok 隧道

```bash
# 停掉旧隧道（如果有）
tmux kill-session -t zrok 2>/dev/null

# 启动新隧道
tmux new-session -d -s zrok "zrok2 access private <TOKEN>"
sleep 4
tmux capture-pane -t zrok -p | head -3   # 确认 tcp://127.0.0.1:9191
```

### 4. SSH 登录

```bash
ssh-keygen -f ~/.ssh/known_hosts -R '[127.0.0.1]:9191' 2>/dev/null
ssh -o StrictHostKeyChecking=no -i ~/.ssh/kaggle_rsa -p 9191 root@127.0.0.1
```

### 5. 修复 PATH（每次新 Session 必须）

```bash
cat >> /root/.bashrc << 'EOF'
export PATH="/opt/bin:/usr/local/cuda/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/nvidia/lib64:/usr/local/cuda/lib64:$LD_LIBRARY_PATH"
EOF
source /root/.bashrc
```

### 6. 验证

```bash
nvidia-smi
python3 -c "import torch; print('CUDA:', torch.cuda.is_available(), 'Devices:', torch.cuda.device_count())"
```

预期：2x Tesla T4, CUDA True, Devices: 2。

---

## 关键文件

| 文件 | 路径 | 作用 |
|------|------|------|
| 启动脚本 | `/home/chiro/projects/infer/learning/kaggle-start.sh` | 一键推送+连隧道+SSH |
| Notebook | `/home/chiro/projects/infer/learning/kaggle-kernel/training.ipynb` | KaggleLink setup |
| 元数据 | `/home/chiro/projects/infer/learning/kaggle-kernel/kernel-metadata.json` | GPU 类型等配置 |
| 文档 | `/home/chiro/projects/infer/learning/kaggle-setup-guide.md` | 完整指南 |

---

## 文件传输

```bash
# 上传
rsync -avz 文件 Kaggle:/kaggle/working/
# 下载
rsync -avz Kaggle:/kaggle/working/文件 ./
```

---

## 停止 Session

Kaggle CLI **不支持停止**，只能删除 kernel 来释放 GPU：

```bash
yes | kaggle kernels delete chiro2001/training
```

这会把 notebook 全部版本删掉。下次 `kaggle kernels push` 会自动重建。

---

## 故障排查

| 问题 | 解决 |
|------|------|
| `Host key verification failed` | `ssh-keygen -R '[127.0.0.1]:9191'` |
| `nvidia-smi: command not found` | `source /root/.bashrc` |
| `torch.cuda.is_available()` = False | 同上，LD_LIBRARY_PATH 没设 |
| zrok 隧道连不上 | 等 60-90s setup 完成，或 `tmux capture-pane -t zrok -p` 看状态 |
| 拿到 P100 不是 T4 | push 时加 `--accelerator NvidiaTeslaT4` |
| `Maximum batch GPU session count` | 先 `yes \| kaggle kernels delete chiro2001/training` |
| Zrok `too many environments` | 去 https://api-v1.zrok.io 释放多余连接 |
