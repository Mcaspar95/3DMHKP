#!/bin/bash -l
#SBATCH -J 3DKP-EG3D-SA-profiles
#SBATCH --array=0-179
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=1:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --constraint="XEON_E5_2637v3"

set -euo pipefail

if [[ ! "${SLURM_ARRAY_TASK_ID}" =~ ^(0|[1-9][0-9]*)$ ]] || \
   [ "${SLURM_ARRAY_TASK_ID}" -ge 180 ]; then
    echo "Invalid array task ID: ${SLURM_ARRAY_TASK_ID}" >&2
    exit 1
fi

if [ "${SLURM_ARRAY_TASK_ID}" -lt 60 ]; then
    export EG3D_SA_MOVE_PROFILE=s1_o1_p1_d1_o4
    profile_dir=s1_o1_p1_d1_o4
elif [ "${SLURM_ARRAY_TASK_ID}" -lt 120 ]; then
    export EG3D_SA_MOVE_PROFILE=s1_p1_d_1_o4
    profile_dir=s1_p1_d_1_o4
else
    export EG3D_SA_MOVE_PROFILE=s1_o1_p1_d1_o4
    profile_dir=s1_o1_p1_d1_o4
fi

export EG3D_SA_RESULT_DIR="${SLURM_SUBMIT_DIR}/results_EG3D_SA_rot/${SLURM_ARRAY_JOB_ID}/${profile_dir}"
export SLURM_ARRAY_TASK_ID="$((SLURM_ARRAY_TASK_ID % 60))"
exec bash "${SLURM_SUBMIT_DIR}/slurm_eg3d_SA_rot.sbatch"
