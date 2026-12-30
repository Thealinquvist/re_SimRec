# -*- coding: UTF-8 -*-
# @Author  : course reproduction

""" SimRec: Graph-less Collaborative Filtering
Reference:
    "Graph-less Collaborative Filtering", Xia et al., WWW'23.
    Paper: https://arxiv.org/abs/2303.08537  |  Code: https://github.com/HKUDS/SimRec

ReChorus adaptation:
    Stage 1: pre-train a LightGCN teacher on the bipartite graph, then freeze it.
    Stage 2: train a light-weight MLP student with:
      - pointwise positive preference main loss (official)
      - prediction-level KL distillation (soft target)
      - embedding-level InfoNCE distillation (teacher high-order layers >=2)
      - self contrastive regularization (uniformity)
      - auxiliary BPR triple loss (--bprreg, optional improvement)
    Inference uses the graph-free student only.

Reproduction note (CPU, Grocery/ML-1M):
    - emb_size 64 + auxiliary BPR (bprreg 1.0) consistently improves over the
      default emb_size 32 reproduction; see results/实验结果汇总.md.
    - teacher_epoch 50 over-fits the frozen teacher and degrades the distilled
      signal; keep teacher_epoch 20.
    - student_depth 2 (extra LayerNorm residual block) was tried but hurt both
      datasets; keep student_depth 1 (original single-block residual transform).

CMD example:
    python main.py --model_name SimRec --emb_size 64 --gnn_layer 2 --teacher_epoch 20 \
        --bprreg 1.0 --cdreg 1e-2 --softreg 1.0 --screg 1.0 \
        --tempsoft 0.03 --tempcd 0.1 --tempsc 1.0 \
        --lr 1e-3 --reg 1e-7 --batch_size 1024 --dataset 'Grocery_and_Gourmet_Food'
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import scipy.sparse as sp
import numpy as np

from models.BaseModel import GeneralModel


def build_adjmat(user_count, item_count, train_mat, selfloop_flag=False):
    """Normalized bipartite adjacency D^-1/2 A D^-1/2."""
    R = sp.dok_matrix((user_count, item_count), dtype=np.float32)
    for user in train_mat:
        for item in train_mat[user]:
            R[user, item] = 1
    R = R.tolil()
    adj_mat = sp.dok_matrix((user_count + item_count, user_count + item_count), dtype=np.float32)
    adj_mat = adj_mat.tolil()
    adj_mat[:user_count, user_count:] = R
    adj_mat[user_count:, :user_count] = R.T
    adj_mat = adj_mat.todok()
    rowsum = np.array(adj_mat.sum(1)) + 1e-10
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    bi_lap = d_mat_inv_sqrt.dot(adj_mat).dot(d_mat_inv_sqrt)
    if selfloop_flag:
        bi_lap = bi_lap + sp.eye(adj_mat.shape[0])
    return bi_lap.tocoo()


def sparse_to_sp_tensor(X):
    coo = X.tocoo()
    i = torch.LongTensor([coo.row, coo.col])
    v = torch.from_numpy(coo.data).float()
    return torch.sparse.FloatTensor(i, v, coo.shape)


class TeacherLightGCN(nn.Module):
    """LightGCN encoder: multi-layer propagation on normalized adjacency."""

    def __init__(self, user_num, item_num, emb_size, n_layers, norm_adj):
        super().__init__()
        self.user_num, self.item_num = user_num, item_num
        self.n_layers = n_layers
        initializer = nn.init.xavier_uniform_
        self.u_emb = nn.Parameter(initializer(torch.empty(user_num, emb_size)))
        self.i_emb = nn.Parameter(initializer(torch.empty(item_num, emb_size)))
        self.norm_adj = norm_adj

    def forward(self, return_layers=False):
        ego = torch.cat([self.u_emb, self.i_emb], dim=0)
        layers = [ego]
        for _ in range(self.n_layers):
            ego = torch.sparse.mm(self.norm_adj, ego)
            layers.append(ego)
        if return_layers:
            return layers
        all_emb = sum(layers)
        return all_emb[:self.user_num], all_emb[self.user_num:]


class StudentMLP(nn.Module):
    """Light-weight residual MLP student: ID embedding + residual transform.

    depth=1 keeps the original single-block LeakyReLU residual transform (shared W,
    no LayerNorm/bias), identical to the paper reproduction.
    depth>=2 appends extra residual Linear+LayerNorm blocks for higher capacity.
    """

    def __init__(self, user_num, item_num, emb_size, depth=1):
        super().__init__()
        initializer = nn.init.xavier_uniform_
        self.u_emb = nn.Parameter(initializer(torch.empty(user_num, emb_size)))
        self.i_emb = nn.Parameter(initializer(torch.empty(item_num, emb_size)))
        self.depth = max(1, depth)
        self.W = nn.Parameter(initializer(torch.empty(emb_size, emb_size)))
        self.extra = nn.ModuleList([
            nn.ModuleList([nn.Linear(emb_size, emb_size), nn.LayerNorm(emb_size)])
            for _ in range(self.depth - 1)
        ])
        self.act = nn.LeakyReLU(negative_slope=0.5)

    def feature(self, emb):
        h = self.act(emb @ self.W) + emb
        for linear, ln in self.extra:
            h = ln(self.act(linear(h)) + h)
        return h

    def forward(self):
        return self.u_emb, self.i_emb

    def pair_score(self, u_emb, i_emb):
        return (self.feature(u_emb) * self.feature(i_emb)).sum(dim=-1)


class SimRec(GeneralModel):
    reader = 'BaseReader'
    runner = 'BaseRunner'
    extra_log_args = ['emb_size', 'gnn_layer', 'teacher_epoch']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=32, help='Embedding size (latdim).')
        parser.add_argument('--gnn_layer', type=int, default=2, help='Teacher GCN layers.')
        parser.add_argument('--teacher_epoch', type=int, default=20, help='Pre-train epochs for teacher.')
        parser.add_argument('--cdreg', type=float, default=1e-2, help='Embedding-level distillation weight.')
        parser.add_argument('--softreg', type=float, default=1.0, help='Prediction-level distillation weight.')
        parser.add_argument('--screg', type=float, default=1.0, help='Self contrastive regularization weight.')
        parser.add_argument('--reg', type=float, default=1e-7, help='Weight decay regularizer (student embeddings).')
        parser.add_argument('--tempsoft', type=float, default=0.03, help='Temperature for prediction distillation.')
        parser.add_argument('--tempcd', type=float, default=0.1, help='Temperature for embedding distillation.')
        parser.add_argument('--tempsc', type=float, default=1.0, help='Temperature for self contrast.')
        parser.add_argument('--student_depth', type=int, default=1, help='Student residual MLP blocks (1=original).')
        parser.add_argument('--bprreg', type=float, default=0.0, help='Auxiliary BPR triple-loss weight (0=disabled).')
        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        GeneralModel.__init__(self, args, corpus)
        self.emb_size = args.emb_size
        self.gnn_layer = args.gnn_layer
        self.teacher_epoch = args.teacher_epoch
        self.cdreg, self.softreg, self.screg = args.cdreg, args.softreg, args.screg
        self.reg = args.reg
        self.tempsoft, self.tempcd, self.tempsc = args.tempsoft, args.tempcd, args.tempsc
        self.student_depth = args.student_depth
        self.bprreg = args.bprreg

        norm_adj = build_adjmat(self.user_num, self.item_num, corpus.train_clicked_set)
        self.norm_adj = sparse_to_sp_tensor(norm_adj).to(self.device)

        self.teacher = TeacherLightGCN(self.user_num, self.item_num, self.emb_size,
                                       self.gnn_layer, self.norm_adj)
        self.student = StudentMLP(self.user_num, self.item_num, self.emb_size,
                                  depth=self.student_depth)
        self.apply(self.init_weights)

        # Stage 1: pre-train teacher before student training.
        self._pretrain_teacher(corpus)

    # ---------- teacher pre-training ----------
    def _pretrain_teacher(self, corpus):
        """Pre-train teacher LightGCN with batched BPR, then freeze it."""
        opt = torch.optim.Adam(self.teacher.parameters(), lr=1e-3, weight_decay=0)
        train_mat = corpus.train_clicked_set
        user_ids = list(train_mat.keys())
        pos_items = [list(train_mat[u]) for u in user_ids]
        # flatten positive interactions
        u_flat, p_flat = [], []
        for u, poss in zip(user_ids, pos_items):
            u_flat += [u] * len(poss)
            p_flat += poss
        u_flat = np.array(u_flat); p_flat = np.array(p_flat)
        n = len(u_flat)
        rng = np.random.default_rng(0)
        bs = 1024
        self.teacher.train()
        for ep in range(self.teacher_epoch):
            perm = rng.permutation(n)
            losses = []
            for start in range(0, n, bs):
                idx = perm[start:start + bs]
                u_t = torch.tensor(u_flat[idx], dtype=torch.long, device=self.device)
                p_t = torch.tensor(p_flat[idx], dtype=torch.long, device=self.device)
                n_t = torch.tensor(rng.integers(0, self.item_num, size=len(idx)),
                                   dtype=torch.long, device=self.device)
                tu, ti = self.teacher()
                pos_s = (tu[u_t] * ti[p_t]).sum(-1)
                neg_s = (tu[u_t] * ti[n_t]).sum(-1)
                bpr = -((pos_s - neg_s).sigmoid() + 1e-8).log().mean()
                opt.zero_grad(); bpr.backward(); opt.step()
                losses.append(bpr.item())
            if (ep + 1) % 5 == 0:
                print('Teacher pre-train epoch %d, BPR loss=%.4f' % (ep + 1, np.mean(losses)))
        for p in self.teacher.parameters():
            p.requires_grad = False
        self.teacher.eval()

    # ---------- helpers ----------
    @staticmethod
    def _info_nce(e1, e2, nodes, temp):
        e1 = F.normalize(e1 + 1e-8, p=2)
        e2 = F.normalize(e2 + 1e-8, p=2)
        p1, p2 = e1[nodes], e2[nodes]
        nume = torch.exp((p1 * p2).sum(dim=-1) / temp)
        deno = torch.exp(p1 @ e2.T / temp).sum(-1) + 1e-8
        return (-torch.log(nume / deno)).mean()

    @staticmethod
    def _neg_expect(a, b, nodes, temp):
        a = F.normalize(a + 1e-8, p=2)
        b = F.normalize(b + 1e-8, p=2)
        pa = a[nodes]
        if a is b:
            diag = torch.diag_embed(pa / temp)
            sim = pa @ b.T / temp - diag
        else:
            sim = pa @ b.T / temp
        return torch.log(torch.exp(sim).sum(-1) + 1e-5).mean()

    # ---------- ReChorus interface ----------
    def forward(self, feed_dict):
        u_ids = feed_dict['user_id']
        i_ids = feed_dict['item_id']
        su, si = self.student()
        u_emb = su[u_ids]
        i_emb = si[i_ids]
        prediction = (self.student.feature(u_emb)[:, None, :] *
                      self.student.feature(i_emb)).sum(dim=-1)
        return {'prediction': prediction.view(feed_dict['batch_size'], -1),
                'su': su, 'si': si, 'u_ids': u_ids, 'i_ids': i_ids}

    def loss(self, out_dict):
        su, si = out_dict['su'], out_dict['si']
        u_ids, i_ids = out_dict['u_ids'], out_dict['i_ids']
        pos_i = i_ids[:, 0]
        B = u_ids.shape[0]

        # frozen teacher embeddings
        with torch.no_grad():
            tu, ti = self.teacher()
            t_layers = self.teacher(return_layers=True)
            high = sum(t_layers[2:]) if len(t_layers) > 2 else t_layers[-1]
            high_u = high[:self.user_num].detach()
            high_i = high[self.user_num:].detach()

        # 1. Official pointwise main loss: -mean(sigmoid(pos score))
        pos_score = self.student.pair_score(su[u_ids], si[pos_i])
        main_loss = -torch.sigmoid(pos_score).mean()

        # 2. Prediction-level KL distillation (sampled triples in batch)
        neg_idx = torch.randint(0, i_ids.shape[1], (B,), device=self.device)
        neg_i = i_ids[torch.arange(B), neg_idx]
        t_pair = (tu[u_ids] * ti[pos_i]).sum(-1) - (tu[u_ids] * ti[neg_i]).sum(-1)
        s_pair = (su[u_ids] * si[pos_i]).sum(-1) - (su[u_ids] * si[neg_i]).sum(-1)
        t_p = (t_pair / self.tempsoft).sigmoid()
        s_p = (s_pair / self.tempsoft).sigmoid()
        soft_distill = -(t_p * (s_p + 1e-8).log() +
                         (1 - t_p) * (1 - s_p + 1e-8).log()).mean()

        # 2b. Auxiliary BPR triple loss: calibrate positive/negative ordering.
        if self.bprreg > 0:
            neg_student = self.student.pair_score(su[u_ids], si[neg_i])
            bpr_loss = -((pos_score - neg_student).sigmoid() + 1e-8).log().mean()
        else:
            bpr_loss = torch.zeros((), device=self.device)

        # 3. Embedding-level distillation: teacher high-order -> student
        emb_distill = (self._info_nce(su, high_u, u_ids, self.tempcd) +
                       self._info_nce(si, high_i, pos_i, self.tempcd))

        # 4. Self contrastive regularization (uniformity)
        self_contrast = (self._neg_expect(su, si, u_ids, self.tempsc) +
                         self._neg_expect(su, su, u_ids, self.tempsc) +
                         self._neg_expect(si, si, pos_i, self.tempsc))

        # 5. weight-decay regularizer on student embeddings
        reg_loss = (self.student.u_emb.norm(2).square() +
                    self.student.i_emb.norm(2).square()) * self.reg

        loss = (main_loss + self.softreg * soft_distill + self.cdreg * emb_distill
                + self.screg * self_contrast + self.bprreg * bpr_loss + reg_loss)

        self._last_losses = {
            'main': float(main_loss.detach()),
            'soft': float(soft_distill.detach()),
            'emb': float(emb_distill.detach()),
            'selfc': float(self_contrast.detach()),
            'bpr': float(bpr_loss.detach()),
        }
        return loss
