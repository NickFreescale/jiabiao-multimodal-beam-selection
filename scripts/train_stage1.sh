#!/bin/bash
# 阶段一训练的 Slurm 作业脚本 (Lochan HPC, 见 服务器配置.md).
#
# 用法 (在服务器的项目根目录, 登录节点上):
#   mkdir -p logs                                                  # 只需一次: 存放作业日志
#   sbatch scripts/train_stage1.sh                                 # 默认配置 (configs/stage1.yaml)
#   sbatch scripts/train_stage1.sh loss.name=bce                   # 脚本后面的 key=value 原样传给训练程序
#   sbatch --gres=gpu:l40s:1 scripts/train_stage1.sh               # 指定 L40S (默认 gpu:1 = 任意空闲 GPU)
#   sbatch --job-name=bce-seq scripts/train_stage1.sh loss.name=bce data.split.mode=sequence
#   sbatch --time=00:30:00 scripts/train_stage1.sh train.epochs=1 train.max_steps_per_epoch=20   # 小作业, 先检查能否跑通
#
# 查看作业: squeue -u $USER      取消: scancel <作业号>
# 屏幕输出: logs/<作业名>-<作业号>.out      训练结果: runs/<作业号>_<作业名>/
#
#SBATCH --job-name=l2p-stage1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail                                  # 出错即停 (不用 -u: conda 的激活脚本里有未定义变量)
export PYTHONUNBUFFERED=1                         # 日志实时写入, 不等缓冲区满
cd "$SLURM_SUBMIT_DIR"                            # 回到提交作业时所在的目录 (项目根目录)

# 临时文件放在计算节点本地 /tmp, 作业结束时删除。
# sbatch 会继承提交窗口的环境变量; 若 TMPDIR 指向家目录 (网络磁盘 NFS), 数据加载子进程退出时
# 清理 pymp-* 临时文件夹会报 "Device or resource busy"。
export TMPDIR="/tmp/${USER}_${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

source ~/anaconda3/etc/profile.d/conda.sh
conda activate l2p

# 按分到的显卡选混合精度: V100 不支持 bf16, 用 fp16 (Tensor Core 加速, 配合 GradScaler); L40S 等较新的显卡用 bf16
# 要用 fp32 对比时, 在命令行传 train.amp=none 覆盖
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
if [[ "$GPU_NAME" == *V100* ]]; then AMP=fp16; else AMP=bf16; fi
for arg in "$@"; do [[ "$arg" == train.amp=* ]] && AMP="${arg#train.amp=}"; done   # 命令行指定的优先
WORKERS=$(( ${SLURM_CPUS_PER_TASK:-8} - 1 ))     # 留 1 个核给主进程

echo "作业 ${SLURM_JOB_ID} (${SLURM_JOB_NAME}) @ $(hostname)"
echo "GPU: ${GPU_NAME}   精度: ${AMP}   数据加载进程: ${WORKERS}"
echo "代码版本: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)   开始: $(date '+%F %T')"
echo "额外参数: $*"

# 脚本里的设定写在前面, 命令行传入的 "$@" 写在后面, 所以命令行可以覆盖它们 (如 train.amp=none)
python -m src.train.train_stage1 --config configs/stage1.yaml \
    train.amp="${AMP}" \
    train.num_workers="${WORKERS}" \
    train.run_name="${SLURM_JOB_ID}_${SLURM_JOB_NAME}" \
    "$@"

echo "结束: $(date '+%F %T')"
