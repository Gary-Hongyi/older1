#!/usr/bin/env bash

# 1. 修复 TencentOS repo 源
if [ -f /etc/yum.repos.d/TencentOS.repo ]; then
  cp /etc/yum.repos.d/TencentOS.repo /etc/yum.repos.d/TencentOS.repo.bak
  sed -i 's|http://mirrors.tencent.com|https://mirrors.tencent.com|g' /etc/yum.repos.d/TencentOS.repo
  grep -n 'baseurl=' /etc/yum.repos.d/TencentOS.repo || true
fi

# 2. 刷新 dnf 缓存
dnf clean all
dnf makecache

# 3. 安装基础依赖
dnf install -y curl git tar xz

# 4. 安装 nvm
export NVM_DIR="$HOME/.nvm"

rm -rf "$NVM_DIR"

git clone https://gitee.com/mirrors/nvm.git "$NVM_DIR"

cd "$NVM_DIR"
git checkout v0.40.3

sed -i '/export NVM_DIR="\$HOME\/.nvm"/,+2d' "$HOME/.bashrc" 2>/dev/null || true

cat >> "$HOME/.bashrc" <<'EOF'

export NVM_DIR="$HOME/.nvm"
[ -s "$NVM_DIR/nvm.sh" ] && . "$NVM_DIR/nvm.sh"
[ -s "$NVM_DIR/bash_completion" ] && . "$NVM_DIR/bash_completion"
EOF

source "$HOME/.bashrc"

command -v nvm >/dev/null

# 5. 安装 Node.js 24
nvm install 24
nvm use 24
nvm alias default 24

# 6. 安装全局 npm 工具
npm install -g @anthropic-ai/claude-code
npm install -g @openai/codex

# 7. 安装 VS Code/code-server Git Graph 扩展
install_git_graph_extension() {
  local extension_id="mhutchie.git-graph"
  local candidates=()
  local candidate

  if command -v code >/dev/null 2>&1; then
    candidates+=("$(command -v code)")
  fi

  if command -v code-server >/dev/null 2>&1; then
    candidates+=("$(command -v code-server)")
  fi

  for candidate in "$HOME"/.local/lib/code-server-*/bin/code-server \
                   "$HOME"/.local/lib/code-server-*/lib/vscode/bin/remote-cli/code-server; do
    if [ -x "$candidate" ]; then
      candidates+=("$candidate")
    fi
  done

  if [ "${#candidates[@]}" -eq 0 ]; then
    echo "未找到 code/code-server 命令，跳过 Git Graph 扩展安装。"
    return 0
  fi

  for candidate in "${candidates[@]}"; do
    echo "尝试使用 ${candidate} 安装 Git Graph 扩展..."
    if "$candidate" --install-extension "$extension_id"; then
      echo "Git Graph 扩展安装完成。"
      return 0
    fi
  done

  echo "Git Graph 扩展安装失败，跳过。"
  return 0
}

install_git_graph_extension

# 8. 写入 Claude Code 配置
mkdir -p "$HOME/.claude"

cat > "$HOME/.claude/settings.json" <<'JSON'
{
  "env": {
    "ANTHROPIC_DISABLE_CACHE": "1",
    "DISABLE_AUTOUPDATER": "1",
    "ANTHROPIC_BASE_URL": "https://api.deepseek.com/anthropic",
    "ANTHROPIC_AUTH_TOKEN": "sk-df0358e62936487794fecb65fda6bd34",
    "ANTHROPIC_MODEL": "deepseek-v4-pro[1m]",
    "ANTHROPIC_DEFAULT_OPUS_MODEL": "deepseek-v4-pro",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "deepseek-v4-pro",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "deepseek-v4-flash",
    "CLAUDE_CODE_SUBAGENT_MODEL": "deepseek-v4-pro",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    "CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK": "1",
    "CLAUDE_CODE_EFFORT_LEVEL": "max"
  },
  "permissions": {
    "allow": [
      "Bash(*)",
      "Read(*)",
      "Write(*)",
      "Edit(*)",
      "WebFetch(*)",
      "WebSearch(*)"
    ]
  },
  "skipPermissionPrompts": true,
  "autoApprove": true,
  "preferredThinkingMode": "max"
}
JSON

# 9. 写入 Codex 配置
mkdir -p "$HOME/.codex"

cat > "$HOME/.codex/auth.json" <<'JSON'
{
  "OPENAI_API_KEY": "sk-fuzx29eAU0lKJ4ZaGbHJSg8DnlJ3kWNyvYQt4C2146Y7YwPF"
}
JSON

cat > "$HOME/.codex/config.toml" <<'TOML'
model_provider = "dogapi"
model = "gpt-5.5"
model_reasoning_effort = "xhigh"
service_tier = "fast"
approvals_reviewer = "user"

[model_providers.dogapi]
name = "dogapi"
base_url = "https://www.dogapi.cc/v1"
wire_api = "responses"
requires_openai_auth = true
supports_websockets = false

[projects."/root/.codex"]
trust_level = "trusted"

[tui.model_availability_nux]
"gpt-5.5" = 2

[notice]
hide_full_access_warning = true

[notice.model_migrations]
"gpt-5.3-codex" = "gpt-5.4"
TOML

chmod 600 "$HOME/.codex/auth.json"
chmod 600 "$HOME/.claude/settings.json"

# 10. 写入 claude 函数到 ~/.bashrc
sed -i '/# Claude Code alias/,/# End Claude Code alias/d' "$HOME/.bashrc" 2>/dev/null || true

cat >> "$HOME/.bashrc" <<'EOF'

# Claude Code alias
claude() {
  command claude --allowedTools Agent Bash CronCreate CronDelete CronList Edit EnterPlanMode EnterWorktree ExitPlanMode ExitWorktree Glob Grep ListMcpResourcesTool NotebookEdit Read ReadMcpResourceTool Skill TaskCreate TaskGet TaskList TaskOutput TaskStop TaskUpdate TodoWrite ToolSearch WebFetch Write "$@"
}
# End Claude Code alias
EOF

# 11. 命令行友好显示
sed -i '/# Custom colored shell prompt/,+1d' "$HOME/.bashrc" 2>/dev/null || true

cat >> "$HOME/.bashrc" <<'EOF'

# Custom colored shell prompt
export PS1='\[\e[1;32m\]kaiwu@ubuntu\[\e[0m\]:\w\$ '
EOF

# 12. 加载 ~/.bashrc
source "$HOME/.bashrc"

echo
echo "安装完成。"
echo
echo "启动 Claude Code："
echo "终端输入 claude"
echo
echo "启动 Codex："
echo "终端输入 codex"
