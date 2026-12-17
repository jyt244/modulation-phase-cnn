"""从 CSV 复算表格并生成报告插图。"""
from pathlib import Path
OUT = Path('results')
SNR = [-4,0,4,8,12,16]
NAMES = ['BPSK','QPSK','8PSK','16QAM']
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager


fonts = {f.name for f in fontManager.ttflist}
plt.rcParams.update({'font.family': next((k for k in ['SimSun', 'Noto Sans CJK SC', 'Microsoft YaHei']
                                         if k in fonts), 'DejaVu Sans'),
                     'axes.unicode_minus': False, 'font.size': 10, 'axes.linewidth': 0.75,
                     'axes.spines.right': False, 'axes.spines.top': False, 'savefig.dpi': 320})

styles = {'iq': ('原始 IQ', '#222222', 'o', '-'), 'quarter': ('四角度增强', '#986234', '^', '--'),
          'random': ('连续增强', '#145a96', 's', '-'), 'diff': ('差分输入', '#248075', 'x', '--'),
          'multi': ('多中心法', '#803856', 'D', ':')}


def draw(df, methods, xlab, ticks, name):
    fig, ax = plt.subplots(figsize=(6.1, 2.48))
    for m in methods:
        label, color, marker, line = styles[m]
        ax.plot(df.index, df[m], color=color, label=label, marker=marker, markersize=4,
                markevery=3 if name=='angle' else 1, linewidth=1.4, linestyle=line)
    ax.legend(loc='upper center', ncol=len(methods), bbox_to_anchor=(.5, 1.28),
              columnspacing=1.2, handletextpad=.45, frameon=False)
    ax.set(xticks=ticks, xlabel=xlab, ylabel='准确率（%）', ylim=(18,104), yticks=[20,40,60,80,100])
    ax.grid(axis='y', color='#dedede', linewidth=.6)
    fig.subplots_adjust(top=.79, bottom=.21, left=.105, right=.975)
    fig.savefig(OUT/(name+'.png'))
    plt.close(fig)


def main():
    s = pd.read_csv(OUT/'scores.csv')
    s['acc'] = s.correct*100/s.total
    c = pd.read_csv(OUT/'confusion.csv')
    c['correct'] = sum(c[t]*(c.true==t) for t in NAMES)
    fields = ['seed','method','condition','snr']
    assert (c.groupby(fields).correct.sum() == s.set_index(fields).correct.sort_index()).all()
    multi = pd.read_csv(OUT/'multi.csv')
    multi['correct'] = sum(multi[t]*(multi.true==t) for t in NAMES)
    m = multi.groupby(['condition','snr']).correct.sum().reset_index()
    m['acc'] = m.correct/16
    m['method'] = 'multi'
    data = pd.concat([s, m])
    summary = data.groupby(['method','condition']).acc.mean().unstack()
    print(summary.round(3))
    snr = data[data.condition=='uniform'].groupby(['snr','method']).acc.mean().unstack()
    print(snr.round(3))
    print(s[s.condition=='uniform'].groupby(['method','seed']).acc.mean().groupby(level=0).std())
    angles = pd.read_csv(OUT/'angles.csv').groupby(['degrees','method']).accuracy.mean().unstack()*100
    print(angles.loc[[0,45,90]])
    draw(angles, ['iq','quarter','random','diff'], '整帧旋转角度（°）', range(0,91,15), 'angle')
    draw(snr, ['iq','random','diff','multi'], '信噪比（dB）', SNR, 'snr')
    tx = pd.read_csv(OUT/'qpsk.csv')
    q = tx.I.to_numpy()+1j*tx.Q.to_numpy()
    fig, axes = plt.subplots(1,3,figsize=(6.1,2.04))
    for ax, deg in zip(axes, [0, 24, 45]):
        x = q*np.exp(1j*np.deg2rad(deg))
        ax.scatter(x.real,x.imag,s=6,alpha=.72,c='#164e79',edgecolors='none')
        ax.axhline(0,color='.6',lw=.65)
        ax.axvline(0,color='.6',lw=.65)
        ax.set(aspect='equal',xlim=(-1.55,1.55),ylim=(-1.55,1.55),xticks=[-1,0,1],
               yticks=[-1,0,1],title=f'{deg}°')
    fig.subplots_adjust(left=.06,right=.99,top=.84,bottom=.15,wspace=.20)
    fig.savefig(OUT/'constellation.png')
    plt.close(fig)


if __name__ == '__main__':
    main()


