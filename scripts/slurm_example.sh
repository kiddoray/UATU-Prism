#!/bin/bash
# One array task per dataset config. Adjust partition, resources and the conda env to your cluster.
#SBATCH --job-name=uatu_prism
#SBATCH --partition=gpu
#SBATCH --time=1-00:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=2
#SBATCH --mem=64G
#SBATCH --array=0-16
#SBATCH --output=logs/%x_%A_%a.out

source activate uatu-prism
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$SLURM_SUBMIT_DIR"

CONFIGS=(configs/*.yaml)
python scripts/run_batch.py "${CONFIGS[$SLURM_ARRAY_TASK_ID]}" \
    --start_id 0 --num_samples 100 --gpus 0,1 --per_gpu 4
