"""把每类一个中心改成每类六个中心，预测时仍不提供信噪比。"""
import numpy as np
import torch
from experiment import OUT, SNR, NAMES, LENGTH, make_data, moments, rotate, save


def main():
    train, _ = make_data(1024, 101)
    test, y = make_data(400, 103)
    centers = moments(train).reshape(len(SNR), 4, 1024, 3).mean(2)
    rows = []
    for name, x in [('zero', test), ('uniform', rotate(test, 203)),
                    ('drift2', rotate(test, 203, 2)), ('drift10', rotate(test, 203, 10))]:
        v = moments(x)
        p = torch.cdist(v, centers.reshape(-1, 3)).argmin(1) % 4
        for snr, yt, yp in zip(SNR, y.chunk(len(SNR)), p.chunk(len(SNR))):
            for i, label in enumerate(NAMES):
                counts = torch.bincount(yp[yt == i], minlength=4).tolist()
                rows.append([name, snr, label, *counts])
        print(name, (p == y).float().mean().item(), (p == y).float().reshape(6,-1).mean(1))
    OUT.mkdir(exist_ok=True)
    q = test[(SNR.index(12)*4+1)*400].cpu().numpy()
    save('qpsk.csv', 'I Q', zip(q.real, q.imag))
    save('multi.csv', 'condition snr true ' + ' '.join(NAMES), rows)
    save('centers.csv', 'snr label m2 m4 power4',
         [[snr, label, *v.tolist()] for snr, group in zip(SNR, centers)
          for label, v in zip(NAMES, group)])


if __name__ == '__main__':
    main()

