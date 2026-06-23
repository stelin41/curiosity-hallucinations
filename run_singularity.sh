#!/bin/bash
#SBATCH --job-name=testcursoa36
#SBATCH --output=job_%j.log
#SBATCH --time=7:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=200
#SBATCH --gres=gpu:1

module load singularity
singularity exec --nv \
 #--bind $STORE/hf_home:/hf_home \
 #--bind $HOME/workspace:/workspace \
 #--env HF_HOME=/hf_home \
 --pwd /workspace \
 curiosoty.sif \
 /usr/bin/python /workspace/idefics.py