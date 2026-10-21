# JiaBiao Su AI Research

面向多模态波束选择的 AI 科研项目，探索 Learning to Probe、Transformer 融合与 Conformal Prediction / Training。

## 当前进度

仓库目前包含研究方案、参考论文和 GPU 显存/吞吐基准脚本。完整的数据预处理、训练、校准和评估流水线仍待实现；`项目框架.md` 中的目录和模块包含后续规划。

## 现有文件

- `项目框架.md`：研究问题、模型方案、实验规划和计算资源分析。
- `Reading List.txt`：参考文献与早期项目记录。
- 根目录中的 PDF：参考论文、课程讲义和幻灯片。
- `scripts/bench_gpu_memory.py`：使用随机输入测试多模态 ResNet + Transformer 模型的 CUDA 显存和吞吐。
- `results/gpu_bench_20261018_015755.json`：已有的 L / M 配置测试记录。
- `requirements.txt`：项目 Python 依赖；PyTorch / torchvision 的单独安装说明在文件开头。

## 环境与运行

本地开发环境使用 Python 3.12。`.venv` 不纳入 Git；新机器需要重新创建环境。

在项目根目录的 PowerShell 中运行：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

根据目标机器的 GPU 和驱动安装匹配的 PyTorch / torchvision；参考 `requirements.txt` 开头的本机安装记录。该文件中的普通依赖列表不包含这两个包。随后安装其余依赖：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

现有基准脚本需要支持 CUDA 的 NVIDIA GPU，使用随机张量，不需要下载真实数据集：

```powershell
.\.venv\Scripts\python.exe scripts/bench_gpu_memory.py --configs L M
```

运行结果输出到终端，并保存为 `results/gpu_bench_<时间戳>.json`。已有结果对应一台特定机器，不能直接代表其他机器的性能。

## GitHub 同步与协作

远端仓库：<https://github.com/NickFreescale/jiabiao-su-ai-research>（私有）。

在新机器上首次获取项目：

```powershell
git clone https://github.com/NickFreescale/jiabiao-su-ai-research.git
cd jiabiao-su-ai-research
```

每次开始工作前获取最新版本：

```powershell
git pull --ff-only
```

完成一批修改后，先检查待提交内容，再保存并上传：

```powershell
git status
git diff
git add README.md scripts/bench_gpu_memory.py
git commit -m "Describe the changes"
git push
```

`git add` 后的文件名按本次实际修改调整。Claude、本地编辑器和其他开发工具可使用同一仓库；让不同任务使用不同分支，并在合并后同步到其他机器。云端 Claude / GPT 工具读取此私有仓库时，还需要在对应服务中连接 GitHub 并授予仓库访问权限。

Git 同步的是已经提交并推送的文件，不会自动实时同步。仓库保留代码、文档、参考 PDF 和小型实验结果；虚拟环境、缓存、密钥、`data/raw/`、`data/processed/`、`data/cache/`、模型权重及训练日志由 `.gitignore` 排除。大型数据集和模型文件需要单独管理。
