# -*- coding: UTF-8 -*-
"""ReChorus Top-K dataset preparation for MovieLens-1M.
Follow the framework leave-one-out protocol (same as built-in Grocery):
  - rating >= 4 treated as positive feedback
  - 5-core iterative filtering (user/item interactions >= 5)
  - per user: last interaction -> test, second-last -> dev, rest -> train
  - 99 sampled unclicked negatives for each dev/test instance
Output: ReChorus/data/MovieLens_1M/ML_1MTOPK/{train,dev,test}.csv
"""
import os
import json
import numpy as np
import pandas as pd

RAW = os.path.join(os.path.dirname(__file__), 'ml-1m', 'ratings.dat')
OUT_DIR = os.path.join(os.path.dirname(__file__), 'ML_1MTOPK')
NEG_NUM = 99
SEED = 0
RANDOM_NEG = 99

os.makedirs(OUT_DIR, exist_ok=True)

# 1. read interactions
rows = []
with open(RAW) as f:
    for line in f:
        uid, iid, rating, ts = line.strip().split('::')
        if float(rating) >= 4:  # positive feedback only
            rows.append((int(uid), int(iid), float(ts)))
df = pd.DataFrame(rows, columns=['user_id', 'item_id', 'time'])
print('positive interactions:', len(df))

# 2. iterative 5-core filtering
def freq(frame, col):
    return frame.groupby(col).size()

while True:
    uf = freq(df, 'user_id')
    if (uf >= 5).all() and (freq(df, 'item_id') >= 5).all():
        break
    keep_u = set(uf[uf >= 5].index)
    df = df[df.user_id.isin(keep_u)]
    keep_i = set(freq(df, 'item_id')[freq(df, 'item_id') >= 5].index)
    df = df[df.item_id.isin(keep_i)]
print('after 5-core: users=%d items=%d interactions=%d' % (
    df.user_id.nunique(), df.item_id.nunique(), len(df)))

# 3. contiguous re-id (1-based, 0 reserved for NaN)
u_map = {u: i + 1 for i, u in enumerate(sorted(df.user_id.unique()))}
i_map = {i: k + 1 for k, i in enumerate(sorted(df.item_id.unique()))}
df['user_id'] = df.user_id.map(u_map)
df['item_id'] = df.item_id.map(i_map)
df = df.sort_values(['user_id', 'time']).reset_index(drop=True)
print('re-id: users=%d items=%d' % (len(u_map), len(i_map)))

# 4. leave-one-out split per user
train, dev, test = [], [], []
rng = np.random.default_rng(SEED)
clicked = {u: set(g.item_id) for u, g in df.groupby('user_id')}
all_items = np.array(sorted(df.item_id.unique()))

for u, g in df.groupby('user_id'):
    g = g.sort_values('time')
    items = g.item_id.tolist()
    times = g.time.tolist()
    if len(items) < 3:
        # keep all in train if too short (should not happen after 5-core)
        for it, t in zip(items, times):
            train.append((u, it, t))
        continue
    train.extend((u, it, t) for it, t in zip(items[:-2], times[:-2]))
    dev.append((u, items[-2], times[-2]))
    test.append((u, items[-1], times[-1]))

train_df = pd.DataFrame(train, columns=['user_id', 'item_id', 'time'])
dev_df = pd.DataFrame(dev, columns=['user_id', 'item_id', 'time'])
test_df = pd.DataFrame(test, columns=['user_id', 'item_id', 'time'])
print('split: train=%d dev=%d test=%d' % (len(train_df), len(dev_df), len(test_df)))

# 5. negative sampling (99 unclicked items)
def sample_neg(frame, seed):
    r = np.random.default_rng(seed)
    negs = []
    for u in frame.user_id.values:
        clicked_u = clicked[u]
        picked = []
        while len(picked) < NEG_NUM:
            cand = r.choice(all_items, size=NEG_NUM)
            for c in cand:
                if c not in clicked_u and c not in picked:
                    picked.append(int(c))
                if len(picked) == NEG_NUM:
                    break
        negs.append(picked)
    return negs

dev_df['neg_items'] = sample_neg(dev_df, seed=1)
test_df['neg_items'] = sample_neg(test_df, seed=2)

# 6. save
train_df.to_csv(os.path.join(OUT_DIR, 'train.csv'), sep='\t', index=False)
dev_df.to_csv(os.path.join(OUT_DIR, 'dev.csv'), sep='\t', index=False)
test_df.to_csv(os.path.join(OUT_DIR, 'test.csv'), sep='\t', index=False)
json.dump({str(k): v for k, v in u_map.items()},
          open(os.path.join(OUT_DIR, 'user2newid.json'), 'w'))
json.dump({str(k): v for k, v in i_map.items()},
          open(os.path.join(OUT_DIR, 'item2newid.json'), 'w'))
print('saved to', OUT_DIR)
