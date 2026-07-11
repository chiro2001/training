#!/bin/bash
# Kaggle 远程开发环境一键启动脚本
# 用法:
#   ./kaggle-start.sh              # 启动 Kaggle Notebook 并打开日志页
#   ./kaggle-start.sh -t <token>   # 已有 Token，直接启动隧道 + SSH
#   ./kaggle-start.sh -t <token> -s   # 启动隧道不自动 SSH
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# 加载 .env（ZROK_TOKEN 等敏感配置）
if [[ -f "$SCRIPT_DIR/.env" ]]; then
    set -a; source "$SCRIPT_DIR/.env"; set +a
fi

KERNEL_DIR="$SCRIPT_DIR/kaggle-kernel"
KERNEL_ID="chiro2001/training"
SSH_KEY="$HOME/.ssh/kaggle_rsa"
SSH_PORT="9191"
ZROK_BIN="zrok2"
TMUX_SESSION="kaggle"

# 远程环境变量（方案 B: 写入 /etc/profile.d，所有 SSH 命令自动生效）
KAGGLE_PATH="/opt/bin:/usr/local/cuda/bin"
KAGGLE_LD_LIBRARY_PATH="/usr/local/nvidia/lib64:/usr/local/cuda/lib64"

# --------------- 颜色 ---------------
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'

log_info()  { echo -e "${CYAN}[INFO]${NC} $*"; }
log_ok()    { echo -e "${GREEN}[OK]${NC} $*"; }
log_warn()  { echo -e "${YELLOW}[WARN]${NC} $*"; }
log_err()   { echo -e "${RED}[ERR]${NC} $*"; }

# --------------- 检查依赖 ---------------
check_deps() {
    local missing=()
    command -v "${ZROK_BIN}" >/dev/null 2>&1 || missing+=("${ZROK_BIN}")
    command -v kaggle >/dev/null 2>&1 || missing+=("kaggle")
    command -v tmux >/dev/null 2>&1 || missing+=("tmux")
    command -v ssh >/dev/null 2>&1 || missing+=("ssh")
    
    if [[ ${#missing[@]} -gt 0 ]]; then
        log_err "缺少依赖: ${missing[*]}"
        echo "安装方法:"
        echo "  zrok2:  下载自 https://github.com/openziti/zrok/releases"
        echo "  kaggle:  pip install kaggle"
        echo "  tmux:    sudo apt install tmux"
        exit 1
    fi
}

# --------------- 检查 SSH 密钥 ---------------
check_ssh_key() {
    if [[ ! -f "$SSH_KEY" ]]; then
        log_err "SSH 私钥不存在: $SSH_KEY"
        echo "请先生成: ssh-keygen -t rsa -b 4096 -f $SSH_KEY"
        exit 1
    fi
    chmod 600 "$SSH_KEY"
}

# --------------- 推送 Kaggle Notebook ---------------
push_kernel() {
    if [[ ! -f "$KERNEL_DIR/kernel-metadata.json" ]]; then
        log_err "kernel 配置目录不存在: $KERNEL_DIR"
        exit 1
    fi

    if [[ -z "${ZROK_TOKEN:-}" ]]; then
        log_err "ZROK_TOKEN 未设置，请在 .env 中添加: ZROK_TOKEN=xxx"
        exit 1
    fi

    # 复制 notebook 并将占位符替换为真实 Token
    local tmp_kernel
    tmp_kernel=$(mktemp -d)
    trap "rm -rf $tmp_kernel" EXIT

    cp "$KERNEL_DIR/kernel-metadata.json" "$tmp_kernel/"
    sed "s/__ZROK_TOKEN__/${ZROK_TOKEN}/g" "$KERNEL_DIR/training.ipynb" > "$tmp_kernel/training.ipynb"

    log_info "推送 Kaggle Notebook (指定 T4)..."
    kaggle kernels push -p "$tmp_kernel" --accelerator NvidiaTeslaT4
    log_ok "推送完成"
}

# --------------- 打开日志页面 ---------------
open_logs() {
    local url="https://www.kaggle.com/code/${KERNEL_ID}"
    log_info "打开 Kaggle 日志页面..."
    log_info "URL: $url"
    
    # 尝试多种方式打开浏览器
    if command -v xdg-open >/dev/null 2>&1; then
        xdg-open "$url" 2>/dev/null &
    elif command -v open >/dev/null 2>&1; then
        open "$url" 2>/dev/null &
    elif command -v wslview >/dev/null 2>&1; then
        wslview "$url" 2>/dev/null &
    else
        log_info "请手动打开: $url"
    fi
    
    echo ""
    log_info "在页面左侧点击 'Logs' 标签，找到类似这行的 Token:"
    echo -e "    ${GREEN}zrok access private xxxxxxxxxxxxxx${NC}"
    echo ""
    echo "然后运行:"
    echo -e "    ${YELLOW}$0 -t <token>${NC}"
}

# --------------- 等待 Token 并提取 ---------------
wait_for_token() {
    local max_wait=180  # 最多等 3 分钟
    local waited=0
    
    log_info "等待 Kaggle notebook 启动 (最多 ${max_wait}s)..."
    
    while [[ $waited -lt $max_wait ]]; do
        sleep 10
        waited=$((waited + 10))
        
        # 检查 kernel 状态
        local kernel_s
        kernel_s=$(kaggle kernels status "$KERNEL_ID" 2>/dev/null || true)
        
        if echo "$kernel_s" | grep -q "RUNNING"; then
            log_info "Notebook 已启动 ($waited s)"
            log_warn "Kaggle CLI 无法获取运行中 kernel 的日志，请手动查看 Token"
            open_logs
            return 1
        fi
    done
    
    log_err "超时：Notebook 未能在 ${max_wait}s 内启动"
    return 1
}

# --------------- 启动 Zrok 隧道 ---------------
start_zrok_tunnel() {
    local token="$1"
    
    # 杀掉旧的隧道
    tmux kill-session -t "$TMUX_SESSION" 2>/dev/null || true
    
    log_info "启动 Zrok 隧道..."
    tmux new-session -d -s "$TMUX_SESSION" "${ZROK_BIN} access private ${token}"
    
    # 等待隧道建立
    sleep 4
    local output
    output=$(tmux capture-pane -t "$TMUX_SESSION" -p 2>/dev/null)
    
    if echo "$output" | grep -q "tcp://127.0.0.1:${SSH_PORT}"; then
        log_ok "隧道已建立: 127.0.0.1:${SSH_PORT}"
        return 0
    else
        log_warn "隧道可能还在建立中，检查状态: tmux attach -t $TMUX_SESSION"
        return 1
    fi
}

# --------------- 修复远程 PATH（方案 B: 将 export 写入 .bashrc guard 之前） ---------------
# 非交互式 bash 会读 .bashrc，但被 [ -z "$PS1" ] && return 拦住了
fix_remote_env() {
    local cmd
    cmd='
if ! grep -q "KAGGLE ENV" /root/.bashrc 2>/dev/null; then
    cat > /tmp/kaggle-env.sh << "ENVEOF"
# KAGGLE ENV - inserted by kaggle-start.sh
export PATH="'"$KAGGLE_PATH"':$PATH"
export LD_LIBRARY_PATH="'"$KAGGLE_LD_LIBRARY_PATH"':$LD_LIBRARY_PATH"
ENVEOF
    # Prepend to .bashrc, before the [ -z "$PS1" ] guard
    head -1 /root/.bashrc > /tmp/bashrc.new
    cat /tmp/kaggle-env.sh >> /tmp/bashrc.new
    tail -n +2 /root/.bashrc >> /tmp/bashrc.new
    mv /tmp/bashrc.new /root/.bashrc
    echo "OK"
else
    echo "SKIP"
fi'
    ssh -o StrictHostKeyChecking=no -o ConnectTimeout=5 \
        -i "$SSH_KEY" -p "$SSH_PORT" root@127.0.0.1 "$cmd"
}

# --------------- 远程执行命令 ---------------
ssh_exec() {
    ssh -o StrictHostKeyChecking=no -o ConnectTimeout=5 \
        -i "$SSH_KEY" -p "$SSH_PORT" root@127.0.0.1 "$*"
}

# --------------- SSH 连接 ---------------
ssh_connect() {
    # 清除旧 host key (每次 Kaggle session 的 host key 不同)
    ssh-keygen -f "$HOME/.ssh/known_hosts" -R "[127.0.0.1]:${SSH_PORT}" 2>/dev/null || true
    
    # 首次连接时写入环境变量到 /etc/profile.d (方案 B)
    log_info "配置远程环境变量..."
    local result
    result=$(fix_remote_env 2>/dev/null)
    if echo "$result" | grep -q "OK"; then
        log_ok "远程 PATH 已配置（/etc/profile.d/kaggle.sh）"
    else
        log_warn "远程环境配置可能失败，稍后手动: source /root/.bashrc"
    fi
    
    log_info "SSH 连接 Kaggle..."
    ssh -o StrictHostKeyChecking=no -i "$SSH_KEY" -p "$SSH_PORT" root@127.0.0.1
}

# --------------- 检查 Kaggle 会话状态 ---------------
check_status() {
    log_info "检查 Kaggle 会话状态..."
    kaggle kernels status "$KERNEL_ID" 2>/dev/null || log_warn "无法获取状态"
    log_info "隧道 session: tmux attach -t $TMUX_SESSION"
}

# --------------- 帮助 ---------------
show_help() {
    cat << 'EOF'
Kaggle 远程开发环境一键启动

用法:
  ./kaggle-start.sh                    启动 Notebook，打开发日志页
  ./kaggle-start.sh -t <token>         直接用 Token 启动隧道 + SSH
  ./kaggle-start.sh -t <token> -n      启动隧道但不自动 SSH
  ./kaggle-start.sh -c                 仅检查当前状态

选项:
  -t <token>    Zrok private token
  -n            不自动 SSH 登录 (和 -t 配合使用)
  -c            检查当前会话状态
  -h            显示帮助
EOF
}

# ================ 主流程 ================

main() {
    local token=""
    local auto_ssh=true
    local check_only=false
    
    while getopts "t:nch" opt; do
        case $opt in
            t) token="$OPTARG" ;;
            n) auto_ssh=false ;;
            c) check_only=true ;;
            h) show_help; exit 0 ;;
            *) show_help; exit 1 ;;
        esac
    done
    
    check_deps
    check_ssh_key
    
    if $check_only; then
        check_status
        exit 0
    fi
    
    if [[ -n "$token" ]]; then
        # 有 Token，直接连
        start_zrok_tunnel "$token"
        if $auto_ssh; then
            ssh_connect
        else
            log_info "隧道已就绪: ssh -i $SSH_KEY -p $SSH_PORT root@127.0.0.1"
        fi
    else
        # 无 Token，推送 notebook 并打开日志页
        push_kernel
        echo ""
        log_info "Notebook 已推送，等待约 60-90 秒启动..."
        echo ""
        
        # 尝试等待 (但 running kernel 日志不可通过 CLI 获取)
        # 直接打开日志页
        sleep 5
        open_logs
    fi
}

main "$@"
