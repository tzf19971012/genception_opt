source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 DVD14_ARM=dino OMP_NUM_THREADS=4 HCCL_WHITELIST_DISABLE=1 PYTHONUNBUFFERED=1 HCCL_HOST_SOCKET_PORT_RANGE=auto HCCL_NPU_SOCKET_PORT_RANGE=auto
export PYTHONPATH=/mnt/sfs_turbo/DVD/experiments/dvd14b_dino_8npu_from3230_20261118/runtime:/mnt/sfs_turbo/DVD/experiments/dvd14b_dino_8npu_from3230_20261118:$PYTHONPATH
cd /mnt/sfs_turbo/DVD/experiments/dvd14b_dino_8npu_from3230_20261118
exec /data/l00580360/miniconda3/envs/wan14b/bin/python -u -m torch.distributed.run --standalone --nproc_per_node=4 --master_port=29878 /mnt/sfs_turbo/DVD/experiments/dvd14b_dino_8npu_from3230_20261118/train_local4.py
