"""Рисунки по сохранённым CSV и JSON. Все подписи и диапазоны соответствуют модели."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
import numpy as np

from analysis import CFG, ROOT, read_scan, spectrum

INK, TEAL, SEA, RUST, AMBER, GRID = '#173544', '#006C70', '#96D9C6', '#A5432E', '#F3CB84', '#D9E1E3'


def dec(value, _=0):
    return f'{value:g}'.replace('.', ',').replace('-', '−')


def style():
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':9.5, 'text.color':INK,
        'axes.labelcolor':INK, 'axes.edgecolor':GRID, 'xtick.color':INK, 'ytick.color':INK,
        'axes.spines.right':False, 'axes.spines.top':False, 'figure.facecolor':'white',
        'legend.frameon':False, 'legend.fontsize':8.6, 'savefig.facecolor':'white'})


def axes(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y', color=GRID, lw=.65)
    ax.tick_params(length=3, width=.6, color=GRID)
    ax.xaxis.set_major_formatter(FuncFormatter(dec)); ax.yaxis.set_major_formatter(FuncFormatter(dec))


def json_result(name):
    return json.loads((ROOT / 'results' / name).read_text(encoding='utf-8'))


def inventory_map():
    events = json_result('events.json'); fig, ax = plt.subplots(figsize=(8, 1.94))
    fills = {'occupied':TEAL,'empty':'#EDF2F3','review':AMBER}
    labels = {'occupied':'Занята','empty':'Свободна','review':'Осмотр'}
    for i in range(8):
        ax.text(i+.5, 2.12, f'{i+1:02d}', ha='center', color='#526D77', fontsize=9)
    for row, key in enumerate(('B','C')):
        y = 1.10 - row*.87
        ax.text(-.18, y+.32, key, ha='right', va='center', fontsize=13, weight='bold')
        for i, cell in enumerate(events[key]):
            st = cell['state']; discrepancy = cell['action']=='reconcile'
            ax.add_patch(Rectangle((i+.04,y), .92,.65, facecolor=fills[st],edgecolor=RUST if discrepancy else 'none',linewidth=2))
            ax.text(i+.50,y+.33,labels[st],ha='center', va='center', fontsize=8.7,
                    color='white' if st=='occupied' else INK)
    ax.set(xlim=(-.48,8.03),ylim=(.05,2.38)); ax.axis('off');fig.subplots_adjust(left=.01,right=.99,top=.98,bottom=.01)
    return fig


def time_profiles():
    fig, axs = plt.subplots(2,1,figsize=(8,3.55),sharex=True)
    for ax,key in zip(axs,('A','C')):
        t,_,r = read_scan(ROOT / 'input' / f'{key}.csv')
        ideal=np.genfromtxt(ROOT / 'input/reference' / f'{key}_clean.csv',names=True,delimiter=',')['clean_range_m']
        for i in range(1,8): ax.axvline(2*i,color=GRID,lw=.6)
        ax.plot(t,r,color=TEAL,lw=1,marker='.',ms=1.0,label='Выход модели LiDAR')
        ax.plot(t,ideal,color=RUST,lw=1,ls='--',label='Чистый профиль')
        ax.set_ylabel(f'{key} · дальность, м');ax.set_ylim(1.86,3.50);ax.set_yticks([2,2.5,3]);axes(ax)
    axs[0].legend(loc='upper left',ncol=2, bbox_to_anchor=(0,1.43));axs[-1].set(xlabel='Время прохода, с',xlim=(0,16),xticks=np.arange(0,17,2));
    fig.subplots_adjust(left=.107,right=.985,bottom=.16,top=.84,hspace=.22)
    return fig


def frame_snr():
    fig, ax=plt.subplots(figsize=(8,2.25))
    for key,color,shape,displace in [('A',TEAL,'o',-.12),('B',RUST,'s',0),('C','#715580','D',.12)]:
        a=np.genfromtxt(ROOT / 'results' / f'{key}_frames.csv',names=True,delimiter=',')
        ax.scatter((a['start_s']+a['end_s'])/2+displace,a['snr_db'],s=25,c=color,marker=shape,label=key,zorder=3)
    axes(ax);ax.set(xlabel='Середина двухсекундного кадра, с',ylabel='ОСШ, дБ',xticks=range(1,16,2),xlim=(.35,15.8));ax.legend(loc='upper left',bbox_to_anchor=(.01,1.21),ncol=3)
    fig.subplots_adjust(left=.098,right=.98,bottom=.23,top=.84)
    return fig


def edge_cases():
    fig,axs=plt.subplots(1,3,figsize=(8.1,2.65),sharey=True)
    _,x,r=read_scan(ROOT / 'input/C.csv');h=CFG['back_wall_m']-r
    for ax,idx,name in zip(axs,(5,7,8),('Малый выступ','Пропуск возвратов','Груз у края')):
        pos=(x/CFG['cell_pitch_m']-(idx-1))*100;sel=(pos>=0)&(pos<100)
        ax.axvspan(20,80,color='#E7F1EF');ax.axhline(.3,ls='--',color=RUST,lw=.9);ax.axhline(.12,ls=':',color=RUST,lw=.9)
        ax.scatter(pos[sel],h[sel],s=7,color=TEAL,linewidths=0);ax.set_title(f'C{idx:02d} · {name}',fontsize=9.0,loc='left',weight='bold')
        axes(ax);ax.set(xlim=(0,100),ylim=(-.24,1.03),xticks=[0,20,50,80,100],yticks=[0,.3,.6,.9]);
    axs[0].set_ylabel('Выступ h, м');fig.supxlabel('Координата внутри ячейки, % её ширины',y=.02,fontsize=9.5)
    fig.subplots_adjust(left=.076,right=.982,bottom=.24,top=.83,wspace=.18)
    return fig


def harmonics():
    data=np.genfromtxt(ROOT/'results/A_spectrum.csv',names=True,delimiter=',');m=json_result('metrics.json')['spectrum_A']
    f,a,phase=data['frequency_hz'],data['amplitude_m'],data['phase_rad'];fig,axs=plt.subplots(2,1,figsize=(8,3.6),sharex=True,gridspec_kw={'height_ratios':[1.35,1]})
    axs[0].plot(f,a,color=TEAL,lw=1.6);axs[0].set(ylabel='Амплитуда, м',yticks=[0,.25,.5],ylim=(-.02,.58));
    mask=(a>=.02*a.max())&(f<=5.2)
    axs[1].scatter(f[mask],phase[mask],s=12,color='#71959D');axs[1].set(xlabel='Частота, Гц',ylabel='Фаза, рад',yticks=[-3,0,3],ylim=(-3.6,3.6));
    for p in m['peaks']:
        for ax,which in ((axs[0],'amplitude_m'),(axs[1],'phase_rad')):
            ax.scatter(p['frequency_hz'],p[which],s=29,color=RUST,zorder=4)
    for ax in axs: axes(ax);ax.set(xlim=(0,5.2),xticks=np.arange(0,5.1,.5))
    fig.subplots_adjust(left=.115,right=.983,top=.97,bottom=.16,hspace=.19)
    return fig


def leakage():
    fig,ax=plt.subplots(figsize=(8,2.8));fs=CFG['samples_per_s'];f0=CFG['speed_m_s']/CFG['cell_pitch_m']
    for win,color,marker,label in [('rect',RUST,'s','Прямоугольное окно'),('hann',TEAL,'o','Окно Ханна')]:
        t=np.arange(15*fs)/fs;f,a,_,_=spectrum(np.cos(2*np.pi*f0*t),fs,win);subset=f<=1.5
        ax.plot(f[subset],20*np.log10(np.maximum(a[subset],1e-8)),label=label,color=color,marker=marker,ms=3,lw=1.3)
    ax.axvline(f0,ls='--',color='#66818A',lw=1,label='Тон 0,5 Гц');axes(ax);ax.set(xlabel='Частота бина, Гц', ylabel='Амплитуда, дБ от 1',xlim=(0,1.45),ylim=(-83,3));ax.legend(loc='upper left',ncol=3,bbox_to_anchor=(0,1.24));
    fig.subplots_adjust(left=.11,right=.978,bottom=.20,top=.82)
    return fig


def comparison():
    m=json_result('validation_metrics.json');fig,ax=plt.subplots(figsize=(8,2.0))
    for y,key in enumerate(('center_edge','center')):
        d=m[key];counts=(d['tp']+d['tn'],d['fn']+d['fp'],d['review_occupied']+d['review_empty']);left=0
        for i,(count,color,name) in enumerate(zip(counts,[TEAL,RUST,AMBER],['Верно','Ошибка','На осмотр'])):
            ax.barh(y,count,left=left,color=color,height=.55,label=name if y==1 else None)
            ax.text(left+count/2,y,str(count),ha='center',va='center',color='white' if i<2 else INK,fontsize=10,weight='bold');left+=count
    ax.set_yticks([0,1],['Центр и края','Только центр']);ax.set_xlim(0,320);ax.set_ylim(-.54,1.65);ax.tick_params(length=0);ax.set_xticks([]);ax.spines[['left','bottom']].set_visible(False);ax.legend(loc='lower left',bbox_to_anchor=(0,-.36),ncol=3)
    fig.subplots_adjust(left=.16,right=.99,bottom=.24,top=.96)
    return fig


PLOTS={'map':inventory_map,'profiles':time_profiles,'frames':frame_snr,'edges':edge_cases,'harmonics':harmonics,'leakage':leakage,'comparison':comparison}


def run():
    style();out=ROOT/'results/figures';out.mkdir(exist_ok=True,parents=True)
    for name,builder in PLOTS.items():
        fig=builder();fig.savefig(out/f'{name}.png',dpi=180);plt.close(fig)


if __name__ == '__main__':
    run()
