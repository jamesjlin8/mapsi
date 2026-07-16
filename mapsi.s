#!/bin/bash -l
#SBATCH -J 'mapsi'
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH -o outLogMapsi
#SBATCH --mail-user=jamesjlin@ucsb.edu
#SBATCH --mail-type=ALL

module purge all
module load anaconda
source activate mapsi

cd $SLURM_SUBMIT_DIR
export OMP_NUM_THREADS=1

python run_mapsi_batch.py \
  --input-dir data/patrick_data \
  --output-dir output \
  --R 33 --L 9200 \
  --volfrac 1.0127e-4 \
  --dsld 3.3e-6 \
  --bkgd 0.00689699 \
  --N 20 --folds 20 --n-sub 4 \
  --moments --mctrials 100000
