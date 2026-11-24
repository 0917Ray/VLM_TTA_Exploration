# GitHub 同步

同步代码、配置、测试和文档；数据、模型权重及实验输出保留在本机。以下命令在仓库根目录执行，远程仓库为 `git@github.com:0917Ray/VLM_TTA_Exploration.git`。

## 1. 首次设置

检查身份与远程：

```bash
git config user.name
git config user.email
git remote -v
```

身份未配置时执行：

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

已有本地仓库无需再次 `git init`；仅在没有 origin 时添加：

```bash
git remote add origin git@github.com:0917Ray/VLM_TTA_Exploration.git
```

## 2. 检查与提交

```bash
git status --short
git diff
git add --dry-run .
```

检查没有数据、权重、运行输出、密钥或无关大文件，再按实际改动选择路径：

```bash
git add README.md guide configs scripts tests smoke_test .gitignore pyproject.toml requirements.txt
git diff --cached
git status --short
git commit -m "Describe the change"
```

`smoke_test/` 下的专用脚本、fixture 和文档可以提交，测试输出统一位于已忽略的 `smoke_test/outputs/`。

## 3. 整合远端与推送

```bash
git fetch origin
git pull --rebase origin main
```

冲突时编辑文件，暂存已解决的文件后继续；下例以 README 为例：

```bash
git add README.md
git rebase --continue
```

取消本次 rebase 使用 `git rebase --abort`。确认 `git status` 后推送；首次使用 `git push -u origin main`，之后使用 `git push`。

## 4. 文件保护与连接排错

`.gitignore` 忽略数据下载/原始数据/划分、模型、正式 `runs/` 和 `smoke_test/outputs/`。已跟踪文件不会因新增 ignore 自动取消跟踪；仅移出索引、保留本地文件：

```bash
git rm --cached path/to/accidentally-tracked-output
```

共享历史不要使用 `git push --force`；确需改写时先确认影响范围，再用 `--force-with-lease`。

SSH 排错：

```bash
ssh -T git@github.com
```

改用 HTTPS：

```bash
git remote set-url origin https://github.com/0917Ray/VLM_TTA_Exploration.git
```
