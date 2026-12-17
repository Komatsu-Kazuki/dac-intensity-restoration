"""Precompute 4 random DAC masks (Laue-expanded) per structure -> SHARD_DIR/masks_K4_a35_wl0.4959_n<N>.npy
usage: [GENF_WL=0.7107] python prep_masks.py SHARD_DIR"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train

d = sys.argv[1]
D = train.load_shards(d)
N = (D['F'].shape[1] - 1) // 2
f = train.wl_files(d, len(D['id']))
train.precompute_masks(D, N, 4, f['wl'], 35, f['masks'])
print('masks done')
