source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=0,1 HCCL_HOST_SOCKET_PORT_RANGE=auto HCCL_NPU_SOCKET_PORT_RANGE=auto OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export PYTHONPATH=/mnt/sfs_turbo/DVD/experiments/dvd13b_dino_fm_sixdata_20261120:/mnt/sfs_turbo/DVD/experiments/dvd13b_dino_fm_sixdata_20261120/cloud_deps:$PYTHONPATH
export DVD_MICRO_BATCH=2 DVD_ACCUMULATION=4 DVD_MEMORY_FRACTION=.85
cd /mnt/sfs_turbo/DVD/experiments/dvd13b_dino_fm_sixdata_20261120
exec /data/l00580360/miniconda3/envs/wan14b/bin/python -u -m torch.distributed.run --standalone --nproc_per_node=2 --master_port=29925 /mnt/sfs_turbo/DVD/experiments/dvd13b_dino_fm_sixdata_20261120/train.py --arm dino
