"""补充检查：固定两套中心，在新生成的信号上复查。"""
import torch
from experiment import make_data, rotate, moments, OUT, save, SNR


def main():
    tx, y = make_data(800, 104)
    train, _ = make_data(1024, 101)
    centers = moments(train).reshape(len(SNR), 4, 1024, 3).mean(2)
    rows = []
    for method, bank in [('moment', centers.mean(0)), ('multi', centers.reshape(-1, 3))]:
        for drift in (0, 2, 10):
            f = moments(rotate(tx, 204, drift))
            pred = torch.cdist(f, bank).argmin(1) % 4
            hits = (pred == y).reshape(len(SNR), -1)
            print(method, drift, int(hits.sum()), len(y), hits.float().mean().item())
            for snr, h in zip(SNR, hits):
                rows.append([method, drift, snr, int(h.sum()), len(h)])
    OUT.mkdir(exist_ok=True)
    save('check.csv', 'method drift snr correct total', rows)


if __name__ == '__main__':
    main()
