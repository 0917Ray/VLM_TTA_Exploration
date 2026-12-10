# GitHub 同步

将代码、配置文件、单元测试、Smoke test 夹具及文档同步至远端仓库（`git@github.com:0917Ray/VLM_TTA_Exploration.git`）；本地数据集、预训练权重及所有实验/验证输出保留在本机。以下命令均在**仓库根目录**执行。

## 1. 首次设置

检查 Git 身份与远端地址：

```bash
git config user.name
git config user.email
git remote -v
```

若尚未配置提交者信息：

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

已有本地仓库无需重复 `git init`；仅在缺少 `origin` 时添加：

```bash
git remote add origin git@github.com:0917Ray/VLM_TTA_Exploration.git
```

## 2. 提交前检查与暂存

若改动涉及实验或绘图代码，提交前先在 `clip` 环境中运行受影响工作流的 Smoke test（入口见 [Smoke test 索引](../smoke_test/README.md)），确认运行完成且产物仅写入已忽略的 `smoke_test/outputs/`。

随后检查工作区改动与预暂存范围，确认不包含数据、权重、运行产物、密钥或大体积临时文件：

```bash
git status --short
git diff
git add --dry-run .
```

按实际需要显式指定受管路径暂存并提交（研究笔记目录 `idea/` 按需选择是否纳入）：

```bash
git add README.md guide configs scripts tests smoke_test .gitignore pyproject.toml requirements.txt
git diff --cached
git status --short
git commit -m "Describe the change"
```

`smoke_test/` 下的专用配置、脚本、fixture 与 `smoke_test/README.md` 纳入版本管理；生成的验证产物统一位于已忽略的 `smoke_test/outputs/`。

## 3. 整合远端与推送

```bash
git fetch origin
git pull --rebase origin main
```

出现冲突时编辑对应文件，暂存解决后的文件再继续 rebase（以 `README.md` 为例）：

```bash
git add README.md
git rebase --continue
```

如需放弃本次 rebase 使用 `git rebase --abort`。确认 `git status` 干净后推送（首次关联上游分支用 `git push -u origin main`，后续用 `git push`）。

## 4. 忽略边界与连接排错

`.gitignore` 默认排除 `data/downloads/`、`data/raw/`、`data/splits/`（保留 `.gitkeep`）、`models/`、`runs/` 及 `smoke_test/outputs/`。已被 Git 跟踪的文件不会因后续修改 `.gitignore` 自动移出索引；若需取消跟踪但保留本机文件：

```bash
git rm --cached path/to/accidentally-tracked-output
```

共享分支请勿使用 `git push --force`；确需改写远端个人分支历史时，先核实范围再使用 `--force-with-lease`。

SSH 连通性检查与切换 HTTPS 远端：

```bash
ssh -T git@github.com
# 若当前网络无法使用 SSH 22 端口，可改用 HTTPS：
git remote set-url origin https://github.com/0917Ray/VLM_TTA_Exploration.git
```
