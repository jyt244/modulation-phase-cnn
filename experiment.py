"""四类数字调制识别。运行 python experiment.py，无需下载数据。"""
import csv
import math
import platform
from pathlib import Path

import numpy as np
import torch
from torch import nn

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
NAMES = ['BPSK', 'QPSK', '8PSK', '16QAM']
SNR = [-4, 0, 4, 8, 12, 16]
LENGTH = 128
SEEDS = [17, 42, 73]
MODES = ['iq', 'quarter', 'random', 'diff']
OUT = Path('results')


def make_data(each, seed):
    """每个信噪比、每种调制各生成 each 帧。先加圆对称噪声，再整体旋转。"""
    rng = np.random.default_rng(seed)
    labels = np.tile(np.repeat(np.arange(4), each), len(SNR))
    snr = np.repeat(SNR, each * 4)
    shape = (len(labels), LENGTH)
    k = rng.integers(0, 16, size=shape)
    points = [np.array([1., -1.]), np.exp(1j * (np.pi/4 + np.arange(4)*np.pi/2)),
              np.exp(1j * np.arange(8)*np.pi/4),
              np.array([a + 1j*b for a in [-3,-1,1,3] for b in [-3,-1,1,3]]) / np.sqrt(10)]
    table = np.stack([np.tile(p, 16//len(p)) for p in points])
    x = table[labels[:, None], k]
    noise = rng.normal(size=shape) + 1j*rng.normal(size=shape)
    x += noise * np.sqrt(0.5 * 10.**(-snr[:, None]/10))
    x /= np.sqrt(np.mean(abs(x)**2, axis=1, keepdims=True))
    return (torch.tensor(x, dtype=torch.complex64, device=DEVICE),
            torch.tensor(labels, dtype=torch.long, device=DEVICE))


def features(x, mode):
    if mode == 'diff':
        x = x[:, 1:] * x[:, :-1].conj()
    return torch.stack([x.real, x.imag], dim=1)


def moments(x):
    return torch.stack([x.square().mean(1).abs(), (x**4).mean(1).abs(),
                        (x.abs()**4).mean(1)], dim=1)


def network():
    layers = []
    for a, b, k in [(2, 24, 3), (24, 48, 3), (48, 64, 3)]:
        layers.extend([nn.Conv1d(a, b, k, padding=1, bias=False),
                       nn.BatchNorm1d(b), nn.ReLU()])
    return nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64, 4))


def fit(train, val, mode, seed):
    x, y = train
    vx, vy = val
    torch.manual_seed(seed)
    net = network().to(DEVICE)
    optim = torch.optim.Adam(net.parameters(), lr=0.003)
    loss = nn.CrossEntropyLoss()
    best, history = -1, []
    rng = np.random.default_rng(seed)
    for epoch in range(1, 17):
        net.train()
        perm = torch.tensor(rng.permutation(len(x)), device=DEVICE)
        # 各组生成同一组随机数，保证下轮样本顺序也一致
        u = torch.tensor(rng.random((len(x), 1)), dtype=torch.float32, device=DEVICE)
        if mode == 'quarter':
            u = torch.floor(4*u)/4
        rot = torch.exp(2j * math.pi * u)
        for idx in perm.split(256):
            z = x[idx]
            if mode in ['quarter', 'random']:
                z = z * rot[idx]
            optim.zero_grad(set_to_none=True)
            err = loss(net(features(z, mode)), y[idx])
            err.backward()
            optim.step()
        net.eval()
        with torch.no_grad():
            pred = predict(net, vx, mode)
            acc = (pred == vy).float().mean().item()
        history.append([seed, mode, epoch, acc])
        if acc > best:
            best, chosen = acc, epoch
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    print(seed, mode, chosen, round(best, 5), flush=True)
    return net, history, chosen


@torch.no_grad()
def predict(model, x, mode):
    if mode == 'moment':
        return torch.cdist(moments(x), model).argmin(1)
    return torch.cat([model(features(a, mode)).argmax(1) for a in x.split(512)])


def rotate(x, seed, drift=0):
    rng = np.random.default_rng(seed)
    angle = rng.uniform(0, 2*np.pi, (len(x), 1))
    angle = angle + np.deg2rad(drift)*np.arange(LENGTH)
    return x * torch.tensor(np.exp(1j*angle), device=DEVICE, dtype=x.dtype)


def save(name, fields, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(fields.split())
        writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(4)
    print(platform.python_version(), np.__version__, torch.__version__, DEVICE)
    print('parameters', sum(p.numel() for p in network().parameters()))
    train = make_data(1024, 101)
    vx, vy = make_data(128, 102)
    val = (rotate(vx, 202), vy)
    tx, ty = make_data(400, 103)
    labels = ty.cpu().numpy()
    tests = {'zero': tx, 'uniform': rotate(tx, 203), 'drift2': rotate(tx, 203, 2),
             'drift10': rotate(tx, 203, 10)}
    history, scores, conf, sweep = [], [], [], []
    f = moments(train[0])
    centers = torch.stack([f[train[1] == i].mean(0) for i in range(4)])
    for seed in SEEDS:
        for mode in (['moment'] if seed == SEEDS[0] else []) + MODES:
            if mode == 'moment':
                model, epoch = centers, 0
            else:
                model, rows, epoch = fit(train, val, mode, seed)
                history.extend(rows)
            for condition, data in tests.items():
                pred = predict(model, data, mode).cpu().numpy()
                for snr, y, p in zip(SNR, np.split(labels, len(SNR)), np.split(pred, len(SNR))):
                    scores.append([seed, mode, epoch, condition, snr, int((y == p).sum()), len(y)])
                    cm = np.bincount(4*y+p, minlength=16).reshape(4, 4)
                    for label, row in zip(NAMES, cm):
                        conf.append([seed, mode, condition, snr, label, *row])
            z = tx.reshape(len(SNR), -1, LENGTH)[SNR.index(12)]
            for deg in range(0, 91, 3):
                p = predict(model, z * complex(np.exp(1j*np.deg2rad(deg))), mode)
                acc = (p == ty[:len(z)]).float().mean().item()
                sweep.append([seed, mode, deg, acc])
            save('scores.csv', 'seed method epoch condition snr correct total', scores)
            save('validation.csv', 'seed method epoch accuracy', history)
            save('confusion.csv', 'seed method condition snr true ' + ' '.join(NAMES), conf)
            save('angles.csv', 'seed method degrees accuracy', sweep)


if __name__ == '__main__':
    main()
