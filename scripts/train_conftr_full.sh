#!/bin/bash
# 整个网络做 conformal training 的 Slurm 作业脚本 (src/conformal/train_conftr_full.py; Lochan HPC, 见 服务器配置.md).
# 用梯度缓存, 每张卡的显存只取决于 --chunk-size (每块 8 个样本时与阶段一 CE 训练相同, 约 4.2 GB),
# 所以每个作业只用 1 张卡; 不同的 batch 分别提交作业, 可以同时跑在不同的卡上。
#
# 用法 (3207481s@lochan.hpc.gla.ac.uk, 登录节点上, 项目根目录 ~/workplace/learning_to_probe/jiabiao-multimodal-beam-selection):
#   测速 (每个 epoch 只训练 3 个 batch; 记下速度、显存, 检查 epoch 0 的验证集集合大小和两遍前向的差异):
#     sbatch --gres=gpu:v100:1 --time=00:30:00 --job-name=cft-speed-c8  scripts/train_conftr_full.sh runs/79398_all-ce --epochs 1 --max-steps 3 --chunk-size 8
#     sbatch --gres=gpu:v100:1 --time=00:30:00 --job-name=cft-speed-c16 scripts/train_conftr_full.sh runs/79398_all-ce --epochs 1 --max-steps 3 --chunk-size 16
#     sbatch --gres=gpu:v100:1 --time=00:30:00 --job-name=cft-speed-c32 scripts/train_conftr_full.sh runs/79398_all-ce --epochs 1 --max-steps 3 --chunk-size 32
#     (显存不够时作业会报 CUDA out of memory 退出, 不影响其他作业; 显存与 batch 无关, 只与 --chunk-size 有关)
#   正式训练 (三种 batch, 其余参数用默认值):
#     sbatch --gres=gpu:v100:1 --time=04:00:00 --job-name=cft-b100  scripts/train_conftr_full.sh runs/79398_all-ce --batch-size 100
#     sbatch --gres=gpu:v100:1 --time=04:00:00 --job-name=cft-b500  scripts/train_conftr_full.sh runs/79398_all-ce --batch-size 500
#     sbatch --gres=gpu:v100:1 --time=04:00:00 --job-name=cft-b1000 scripts/train_conftr_full.sh runs/79398_all-ce --batch-size 1000
# 脚本后面的参数原样传给训练程序, 写在脚本默认值之后, 所以可以覆盖它们 (如 --amp none、--name xxx)。
#
# 查看作业: squeue -u 3207481s      取消: scancel <作业号>
# 屏幕输出: logs/<作业名>-<作业号>.out      训练结果: runs/conftr_full/<作业号>_<作业名>/
#
#SBATCH --job-name=cft-full
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail                                  # 出错即停 (不用 -u: conda 的激活脚本里有未定义变量)
export PYTHONUNBUFFERED=1
cd "$SLURM_SUBMIT_DIR"

# 临时文件放在计算节点本地 /tmp (原因见 scripts/train_stage1.sh)
export TMPDIR="/tmp/${USER}_${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

source ~/anaconda3/etc/profile.d/conda.sh
conda activate l2p

# V100 不支持 bf16, 用 fp16 (配合 GradScaler); L40S 等较新的显卡用 bf16。命令行传 --amp 时以命令行为准
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
if [[ "$GPU_NAME" == *V100* ]]; then AMP=fp16; else AMP=bf16; fi
WORKERS=$(( ${SLURM_CPUS_PER_TASK:-8} - 1 ))     # 留 1 个核给主进程

echo "作业 ${SLURM_JOB_ID} (${SLURM_JOB_NAME}) @ $(hostname)"
echo "GPU: ${GPU_NAME}   默认精度: ${AMP}   数据加载进程: ${WORKERS}"
echo "代码版本: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)   开始: $(date '+%F %T')"
echo "参数: $*"

python -m src.conformal.train_conftr_full \
    --amp "${AMP}" \
    --num-workers "${WORKERS}" \
    --name "${SLURM_JOB_ID}_${SLURM_JOB_NAME}" \
    "$@"

echo "结束: $(date '+%F %T')"
