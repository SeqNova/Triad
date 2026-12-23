"""Triad joint-attention model with drug and protein context streams."""

from experiment import (
    PROTOCOLS,
    FEATURES,
    TrainingOutputs,
    parse_device,
    resolve_device,
    save_checkpoint,
    split_path,
    add_options,
    check_args,
    check_features,
    dump_scores,
    write_json,
)
import argparse
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn, torch.nn.functional as F, torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    average_precision_score,
    accuracy_score,
)


class BANLayer(nn.Module):
    def __init__(self, v_dim, q_dim, h_dim=128, h_out=2, k=3, dropout=0.2):
        super().__init__()
        self.k = k
        self.h_out = h_out
        self.h_dim = h_dim
        self.v_net = nn.Sequential(nn.Linear(v_dim, h_dim * k), nn.ReLU(), nn.Dropout(dropout))
        self.q_net = nn.Sequential(nn.Linear(q_dim, h_dim * k), nn.ReLU(), nn.Dropout(dropout))
        self.h_mat = nn.Parameter(torch.randn(1, h_out, 1, h_dim * k) * 0.02)
        self.h_bias = nn.Parameter(torch.zeros(1, h_out, 1, 1))
        self.p_net = nn.AvgPool1d(k, stride=k)
        self.norm = nn.LayerNorm(h_dim)

    def pool(self, v_, q_, att):
        f = torch.einsum("bvk,bvq,bqk->bk", v_, att, q_)
        return self.p_net(f.unsqueeze(1)).squeeze(1) * self.k

    def forward(self, v, q):
        v_ = self.v_net(v)
        q_ = self.q_net(q)
        att = torch.einsum("xhyk,bvk,bqk->bhvq", self.h_mat, v_, q_) + self.h_bias
        B, H, T, L = att.shape
        att = F.softmax(att.view(B, H, T * L), dim=2).view(B, H, T, L)
        logits = self.pool(v_, q_, att[:, 0])
        for i in range(1, H):
            logits = logits + self.pool(v_, q_, att[:, i])
        return self.norm(logits), att


def attn_entropy(att):
    # att: [B,H,T,L] joint distribution per glimpse (sums to 1 over T*L)
    B, H, T, L = att.shape
    a = att.view(B, H, T * L).clamp_min(1e-12)
    ent = -(a * a.log()).sum(dim=2)  # [B,H] entropy of each glimpse
    return ent.mean() / np.log(T * L)  # normalised to [0,1]


class BiModalF_BAN_Hybrid(nn.Module):
    def __init__(self, protein_dim=640, drug_dim=768, hid=128, dropout=0.2, h_out=2, k=3):
        super().__init__()
        self.ban = BANLayer(drug_dim, protein_dim, hid, h_out, k, dropout)
        self.dpool = nn.Linear(drug_dim, hid)
        self.ppool = nn.Linear(protein_dim * 2, hid)
        self.fc1 = nn.Linear(hid * 3, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.out = nn.Linear(512, 2)
        self.drop = nn.Dropout(dropout)
        self.act = nn.LeakyReLU()

    def forward(self, drug_tok, protein):
        f, att = self.ban(drug_tok, protein)
        dp = self.act(self.dpool(drug_tok.mean(1)))
        pp = self.act(self.ppool(torch.cat([protein.mean(1), protein.max(1).values], dim=1)))
        x = torch.cat([f, dp, pp], dim=1)
        x = self.drop(x)
        x = self.act(self.fc1(x))
        x = self.drop(x)
        x = self.act(self.fc2(x))
        return self.out(x), att


class DS(Dataset):
    def __init__(self, s, dt, pr):
        self.s = s
        self.dt = dt
        self.pr = pr

    def __len__(self):
        return len(self.s)

    def __getitem__(self, i):
        r = self.s[i]
        return self.dt[int(r[0])], self.pr[int(r[1])], torch.tensor([int(r[2])])


def coll(b):
    return b


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, help="Name of the input dataset directory")
    ap.add_argument("--type", default="random", choices=PROTOCOLS)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epoch", type=int, default=150)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=64)
    devices = ap.add_mutually_exclusive_group()
    devices.add_argument("--device", default="auto", metavar="DEVICE",
                         help="auto (default), cpu, cuda or cuda:N")
    devices.add_argument("--cuda", type=int, metavar="N", help="Alias for --device cuda:N")
    ap.add_argument("--output_file", required=True)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--h_out", type=int, default=2)
    ap.add_argument("--model", default="hybrid", choices=("hybrid",))
    ap.add_argument("--opt", default="adam", choices=("adam", "sgd"))
    ap.add_argument(
        "--lam_sparse", type=float, default=0.0
    )  # attention-entropy (sparsity) penalty
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--hid", type=int, default=128)
    ap.add_argument(
        "--save-best", action="store_true", help="Save a checkpoint on validation improvement"
    )
    add_options(ap)
    a = ap.parse_args()
    request = a.device if a.cuda is None else f"cuda:{a.cuda}"
    try:
        a.requested_device = request if request == "auto" else parse_device(request)
        a.device = resolve_device(a.requested_device, torch.cuda)
    except (ValueError, argparse.ArgumentTypeError) as exc:
        ap.error(str(exc))
    dev = torch.device(a.device)
    a.cuda = dev.index
    a.torch_version = str(torch.__version__)
    a.cuda_version = torch.version.cuda if dev.type == "cuda" else None
    a.device_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU"
    print(f"Device: {dev} ({a.device_name}) | torch {a.torch_version} | "
          f"CUDA {a.cuda_version or 'unused'}", flush=True)
    check_args(ap, a)
    outputs = TrainingOutputs(ap, a)
    check_features(ap, a.dataset)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dt = [
        torch.FloatTensor(np.asarray(x, np.float32))
        for x in np.load(str(FEATURES) + "/" + a.dataset + "/drugtokens.npy", allow_pickle=True)
    ]
    pr = [
        torch.FloatTensor(np.asarray(x, np.float32))
        for x in np.load(
            str(FEATURES) + "/" + a.dataset + "/proteinsembeddings-base.npy", allow_pickle=True
        )
    ]
    print(
        "model="
        + a.model
        + " opt="
        + a.opt
        + " lam_sparse="
        + str(a.lam_sparse)
        + " hid="
        + str(a.hid)
        + " drop="
        + str(a.dropout)
        + " h_out="
        + str(a.h_out)
        + " drugs="
        + str(len(dt))
        + " prots="
        + str(len(pr)),
        flush=True,
    )
    allres = []
    for fold in a.fold_ids:
        b = str(split_path(a.dataset, a.type, fold))
        tr = pd.read_csv(b + "/train/samples.csv").values
        va = pd.read_csv(b + "/valid/samples.csv").values
        te = pd.read_csv(b + "/test/samples.csv").values
        L = {
            k: DataLoader(DS(v, dt, pr), batch_size=a.batch, shuffle=(k == "tr"), collate_fn=coll)
            for k, v in [("tr", tr), ("va", va), ("te", te)]
        }
        model = BiModalF_BAN_Hybrid(hid=a.hid, dropout=a.dropout, h_out=a.h_out).to(dev)
        if any(p.device != dev for p in model.parameters()):
            raise RuntimeError(f"Model did not move to {dev}")
        opt = (
            optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-4)
            if a.opt == "adam"
            else optim.SGD(
                model.parameters(), lr=a.lr, momentum=0.9, nesterov=True, weight_decay=1e-4
            )
        )
        CE = nn.CrossEntropyLoss()

        def ev(loader):
            model.eval()
            T = []
            S = []
            P = []
            E = []
            with torch.no_grad():
                for batch in loader:
                    for d, p, y in batch:
                        o, att = model(d.unsqueeze(0).to(dev), p.unsqueeze(0).to(dev))
                        s = F.softmax(o, 1)[0, 1].item()
                        T.append(int(y.item()))
                        S.append(s)
                        P.append(int(s > 0.5))
                        E.append(attn_entropy(att).item())
            ev.last = (list(T), list(S))
            return (
                roc_auc_score(T, S),
                average_precision_score(T, S),
                precision_score(T, P, zero_division=0),
                recall_score(T, P, zero_division=0),
                accuracy_score(T, P),
                float(np.mean(E)),
            )

        best = None
        bauc = -1
        bep = 0
        nimp = 0
        best_ts = None
        for ep in range(1, a.epoch + 1):
            if a.opt == "sgd" and ep % 5 == 0:
                opt.param_groups[0]["lr"] *= 0.5
            model.train()
            for batch in L["tr"]:
                opt.zero_grad()
                for d, p, y in batch:
                    o, att = model(d.unsqueeze(0).to(dev), p.unsqueeze(0).to(dev))
                    loss = CE(o, y.to(dev))
                    if a.lam_sparse > 0:
                        loss = loss + a.lam_sparse * attn_entropy(att)
                    loss.backward()
                opt.step()
            vauc = ev(L["va"])[0]
            if vauc > bauc:
                m = ev(L["te"])
                bauc = vauc
                best_ts = ev.last
                best = dict(
                    AUC_test=m[0],
                    PRAUC=m[1],
                    precision_test=m[2],
                    recall_test=m[3],
                    ACC_test=m[4],
                    F1=2 * m[2] * m[3] / (m[2] + m[3] + 1e-5),
                    attn_entropy=m[5],
                )
                if a.save_best:
                    save_checkpoint(model, outputs.checkpoints[fold], first=bep == 0)
                bep = ep
                nimp = 0
                print(
                    "F"
                    + str(fold)
                    + " E"
                    + str(ep)
                    + " vAUC="
                    + format(vauc, ".4f")
                    + " tAUPRC="
                    + format(m[1], ".4f")
                    + " tF1="
                    + format(best["F1"], ".4f")
                    + " attnH="
                    + format(m[5], ".3f")
                    + "*",
                    flush=True,
                )
            else:
                nimp += 1
            if nimp >= a.patience:
                break
        if best is None:
            raise RuntimeError("No valid checkpoint")
        best["AUPRC"] = best["PRAUC"]
        best["fold"] = fold
        best["best_epoch"] = bep
        allres.append(best)
        dump_scores(a, fold, *best_ts)
        print(
            "[FOLD "
            + str(fold)
            + "] AUPRC="
            + format(best["PRAUC"], ".4f")
            + " F1="
            + format(best["F1"], ".4f")
            + " AUC="
            + format(best["AUC_test"], ".4f")
            + " attnH="
            + format(best["attn_entropy"], ".3f"),
            flush=True,
        )
    avg = {
        k: float(np.mean([r[k] for r in allres]))
        for k in [
            "AUC_test",
            "PRAUC",
            "AUPRC",
            "ACC_test",
            "precision_test",
            "recall_test",
            "F1",
            "attn_entropy",
        ]
    }
    write_json(
        outputs.summary,
        {"average": avg, "folds": allres},
        a,
    )
    print("[SUMMARY]", json.dumps(avg), flush=True)


if __name__ == "__main__":
    main()
