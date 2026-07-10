# Kaggle GPU 环境搭建与使用指南

## 环境概况

| 项目 | 详情 |
|------|------|
| 价格 | 免费 |
| GPU | 2x NVIDIA Tesla T4，各 15GB 显存 |
| GPU 周配额 | 30 小时（每周日 UTC 重置） |
| 会话时长 | Save & Run All 模式最长 12 小时 |
| RAM | 29 GB |
| CPU | 4 核 |
| 持久化存储 | `/kaggle/working` (20GB) |
| 下载速度 | 1-2 GBps |
| CUDA | 13.0 |
| Driver | 580.159.04 |
| PyTorch | 预装，CUDA 12.8 支持 |

## 前置准备（一次性）

### 1. 注册 Kaggle

- [https://www.kaggle.com](https://www.kaggle.com) → Google 账号登录
- 右上角头像 → Settings → Phone Verification → 手机验证（GPU 必需）

### 2. 注册 Zrok

- [https://myzrok.io](https://myzrok.io) → GitHub 登录
- 确认计划为 Starter（免费，2 环境连接，5GB/天流量）
- [https://api-v1.zrok.io](https://api-v1.zrok.io) 获取 Account Token
- 当前 Token: `<YOUR_ZROK_TOKEN>`（注意保密，已写入 Kaggle Secrets `KAGGLELINK_TOKEN`）

### 3. 生成 SSH 密钥

```bash
# 已生成于
~/.ssh/kaggle_rsa      # 私钥
~/.ssh/kaggle_rsa.pub  # 公钥
```

### 4. 本地安装 zrok

```bash
# 已安装于 /usr/local/bin/zrok2 (v2.0.4)
zrok2 enable <Zrok Account Token>
```

### 5. SSH 配置

`~/.ssh/config` 已配置好：

```
Host Kaggle
    HostName 127.0.0.1
    UserKnownHostsFile /dev/null
    StrictHostKeyChecking no
    IdentityFile ~/.ssh/kaggle_rsa
    Port 9191
    User root
```

### 6. GitHub 公钥

公钥已上传至：https://github.com/chiro2001/training/blob/master/kaggle_rsa.pub

Raw URL: `https://raw.githubusercontent.com/chiro2001/training/master/kaggle_rsa.pub`

### 7. Kaggle Secrets

在 Kaggle Notebook 的 Add-ons → Secrets 中已配置：

| Secret 名 | 值 |
|-----------|-----|
| `KAGGLELINK_TOKEN` | Zrok Account Token |
| `KAGGLELINK_KEYS_URL` | `https://raw.githubusercontent.com/chiro2001/training/master/kaggle_rsa.pub` |

## 每次使用流程

### Step 1: 在 Kaggle 上启动环境

1. 打开 [https://www.kaggle.com/code](https://www.kaggle.com/code)
2. 新建或打开已有的 KaggleLink Notebook
3. 右侧 Session options：
   - **Accelerator**: GPU T4 x2
   - **Internet**: On
4. 在 Notebook 第一个 Cell 输入：

```python
# 从 Secrets 加载配置（可选，也可直接用明文 Token）
from kaggle_secrets import UserSecretsClient
import os
user_secrets = UserSecretsClient()
os.environ['KAGGLELINK_TOKEN'] = user_secrets.get_secret("KAGGLELINK_TOKEN")
os.environ['KAGGLELINK_KEYS_URL'] = user_secrets.get_secret("KAGGLELINK_KEYS_URL")
```

第二个 Cell：

```bash
!curl -sS https://bhdai.github.io/setup | bash -s -- -k $KAGGLELINK_KEYS_URL -t $KAGGLELINK_TOKEN
```

或不使用 Secrets，直接一行：

```bash
!curl -sS https://bhdai.github.io/setup | bash -s -- -k https://raw.githubusercontent.com/chiro2001/training/master/kaggle_rsa.pub -t <YOUR_ZROK_TOKEN>
```

5. 右上角 **Save Version → Save & Run All**（以后台模式运行，避免空闲超时断开）

> **注意**：每次 Save & Run All 最多跑 12 小时，12 小时后需重新操作。

### Step 2: 获取 Private Token

- 左下角 **Active Events** → **Open Logs in Viewer**
- 找到类似输出：`Zrok Share Token: xxxxxxxxxxxxxxxx`

### Step 3: 本地建立隧道

```bash
# 在 tmux 中持久运行
tmux new -s zrok zrok2 access private <Private Token>
# 或已启动的 session 继续用
tmux attach -t zrok-tunnel
```

隧道建立后显示 `tcp://127.0.0.1:9191 -> xxxxxxxxxxxxxxxx`。

### Step 4: SSH 登录

```bash
ssh Kaggle
```

或完整命令：

```bash
ssh -i ~/.ssh/kaggle_rsa -p 9191 root@127.0.0.1
```

### Step 5: 验证环境

登录后自动可用（PATH 已写入 `.bashrc`）：

```bash
nvidia-smi
python3 -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.device_count())"
```

预期输出：

```
Fri Jul 10 14:10:17 2026
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 580.159.04             Driver Version: 580.159.04     CUDA Version: 13.0     |
+-----------------------------------------+------------------------+----------------------+
|   0  Tesla T4                       Off |   00000000:00:04.0 Off |                    0 |
|   1  Tesla T4                       Off |   00000000:00:05.0 Off |                    0 |
+-----------------------------------------+------------------------+----------------------+

CUDA: True
Count: 2
  GPU 0: Tesla T4
  GPU 1: Tesla T4
```

## 环境变量（已自动配置）

登录后 `.bashrc` 已包含：

```bash
export PATH="/opt/bin:/usr/local/cuda/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/nvidia/lib64:/usr/local/cuda/lib64:$LD_LIBRARY_PATH"
```

## 文件传输

```bash
# 上传到 Kaggle
rsync -avz 本地文件 Kaggle:/kaggle/working/

# 从 Kaggle 下载
rsync -avz Kaggle:/kaggle/working/远端文件 ./

# 笔记：数据建议放 /kaggle/working（持久化 20GB），临时文件放 /kaggle/temp
```

## 节省 GPU 配额的技巧

- 调试代码时切到 **CPU** 模式（Accelerator: None），确认没问题再开 GPU 跑
- GPU 配额按 Session 时长计（不是 GPU 利用率），不跑训练就切 CPU
- 配额每小时从 30h 递减，可见计数器在 Session options 面板

## KaggleLink Notebook 模板

Kaggle 上新建 Notebook，内容如下：

```python
# Cell 1: 加载 Secrets
from kaggle_secrets import UserSecretsClient
import os
user_secrets = UserSecretsClient()
os.environ['KAGGLELINK_TOKEN'] = user_secrets.get_secret("KAGGLELINK_TOKEN")
os.environ['KAGGLELINK_KEYS_URL'] = user_secrets.get_secret("KAGGLELINK_KEYS_URL")
```

```bash
# Cell 2: 一键启动 SSH 环境
!curl -sS https://bhdai.github.io/setup | bash -s -- -k $KAGGLELINK_KEYS_URL -t $KAGGLELINK_TOKEN
```

## 故障排查

| 问题 | 解决 |
|------|------|
| GPU 选项灰色 | 手机验证没做 |
| Save & Run All 后 Log 里无 Private Token | 等 1-2 分钟，refresh Logs |
| `zrok2 access private` 报 connection 错误 | 检查 Kaggle Notebook 的 Internet 是否打开 |
| SSH 连上但 nvidia-smi 找不到 | `source /root/.bashrc` |
| Zrok 连不上 | 去 https://api-v1.zrok.io 检查是否有多余活跃连接，释放掉再试 |
| Session 总是提前断 | 必须用 Save & Run All 后台模式，交互式会空闲超时 |

## 相关链接

- KaggleLink: https://github.com/bhdai/kagglelink
- Zrok: https://myzrok.io
- Kaggle Notebooks: https://www.kaggle.com/code
- SSH 公钥: https://github.com/chiro2001/training
