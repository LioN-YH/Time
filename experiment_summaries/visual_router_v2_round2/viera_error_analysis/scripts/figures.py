"""绘制论文小节的三幅双联图。读取同目录数据副本，不需要神经网络、原始缓存或联网。"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from matplotlib.font_manager import FontProperties
CJK=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name()

BASE=Path(__file__).resolve().parents[1]
DATA=BASE/'thesis/data'
DEST=BASE/'thesis/figures'
DEST.mkdir(exist_ok=True)
INK='#182D43'; TEAL='#00756E'; ORANGE='#BC4E22'; GRAY='#475765'
plt.rcParams.update({'font.family':[CJK,'DejaVu Sans'],'font.size':11.4,'text.color':INK,
    'axes.edgecolor':'#8694A1','axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,
    'axes.labelcolor':INK,'axes.unicode_minus':False,'xtick.color':GRAY,'ytick.color':GRAY,
    'legend.frameon':False,'legend.fontsize':10.6,'pdf.fonttype':42,'axes.linewidth':.8,
    'axes.titlesize':12.0,'axes.titlecolor':INK,'axes.titlepad':9,'xtick.labelsize':10.5,'ytick.labelsize':10.5})

def canvas(height,margin=.825):
    """等宽双栏，中文注释和轴刻度在缩到论文版芯时仍可区分。"""
    fig,ax=plt.subplots(1,2,figsize=(9.25,height))
    fig.subplots_adjust(left=.098,right=.972,bottom=.195,top=margin,wspace=.31)
    for a in ax:
        a.grid(axis='y',color='#DCE4E7',lw=.7)
        a.tick_params(length=3,pad=3)
    return fig,ax

def finish(fig,name):
    """位图用于 Word，另存嵌入字体的矢量版本便于缩放。"""
    for ext in ['png','pdf']:
        fig.savefig(DEST/(name+'.'+ext),dpi=320,facecolor='white')
    plt.close(fig)

def distribution():
    """左图选用经验超越比例，避免极长尾在直方图中被分箱边界掩盖。"""
    # 每一批都必须沿同一个 MSE 顺序累加 MAE 和 MSE，不能各自重排。
    parts=[]
    for tag,n in [('round2_test_expanded',15000),('pilot_test',75000)]:
        d=pd.concat([pd.read_csv(f) for f in sorted((BASE/'windows').glob(tag+'_*.csv'))],ignore_index=True)
        d=d.sort_values('mse_rank')
        assert len(d)==d.sample_key.nunique()==n
        parts.append(pd.DataFrame(dict(n=n,rank=d.mse_rank,mse=d.ViERA_mse,
                       ae=d.ViERA_mae.cumsum()/d.ViERA_mae.sum(),se=d.ViERA_mse.cumsum()/d.ViERA_mse.sum())))
    df=pd.concat(parts)
    fig,(a,b)=canvas(3.98,.87)
    for n,c,style,label in [(75000,TEAL,'-','大规模'),(15000,ORANGE,'--','中等规模')]:
        g=df[df.n==n]
        # 超越曲线仅画严格为正的阈值范围，分母仍包括零误差窗。
        x=g.mse.to_numpy(); x=x[x>=.01]
        xx,i=np.unique(-x,return_index=True)
        count=np.r_[i[1:],len(x)]
        a.step(-xx,100*count/n,where='post',lw=1.95,ls=style,c=c,label=label)
        a.scatter(x[0],100/n,c=c,s=22,zorder=4)
    a.set(xscale='log',yscale='log',xlim=(.01,3e7),ylim=(.00095,150),
          xlabel='逐窗 MSE 阈值',ylabel='达到阈值的窗口占比（%）')
    a.set_xticks([.01,1,100,1e4,1e6]); a.set_yticks([.001,.01,.1,1,10,100],['0.001','0.01','0.1','1','10','100'])
    a.yaxis.set_minor_locator(NullLocator()); a.xaxis.set_minor_locator(NullLocator())
    a.legend(loc='upper right',borderaxespad=.15,handlelength=2.2)
    a.set_title('（a）两批测试窗口的误差分布')
    g=df[df.n==75000]
    for col,c,style,label in [('se',TEAL,'-','平方误差'),('ae',ORANGE,'--','绝对误差')]:
        b.plot(g['rank'],100*g[col],c=c,lw=2.15,ls=style,label=label)
        v=g[col].iat[2]*100
        b.scatter(3,v,c=c,s=25,zorder=3)
        b.annotate(f'{v:.2f}%',(3,v),xytext=(8,78 if col=='se' else 19),color=c,fontsize=11.5,
                   arrowprops={'arrowstyle':'-','color':c,'lw':.85})
    b.set(xscale='log',xlim=(1,92000),ylim=(-3,105),xlabel='按 MSE 降序纳入的窗口数',ylabel='累计误差占比（%）')
    b.set_xticks([1,10,100,1000,10000,75000],['1','10','100','1千','1万','7.5万'])
    b.set_yticks([0,25,50,75,100]); b.xaxis.set_minor_locator(NullLocator())
    b.set_title('（b）大规模子集的累计误差贡献')
    b.legend(loc='center left',bbox_to_anchor=(.04,.48),handlelength=2.2)
    finish(fig,'fig_1_tail')

def matched(s):
    """同 UTC 时刻对照。特意保留各自的原始量纲和 y 轴范围，以免轻微变化完全不可见。"""
    fig,axes=canvas(3.38,.76)
    for a,(it,win,lab,ytop) in zip(axes,[(10059,23,'（a）中等规模',100),(4308,33,'（b）大规模',384)]):
        g=s[s.sample_key.str.endswith(f'item{it}__ch4__win{win}') & s.utc.between('2023-07-28 07:00:00','2023-07-28 10:00:00')]
        x=np.arange(len(g))
        a.axvspan(6.6,9.4,facecolor='#F9E8D7',zorder=0)
        a.plot(x,g.actual_raw,color=INK,marker='o',ms=3.8,lw=1.65,label='实测值')
        a.plot(x,g.ViERA_mean_plot_raw,ls='--',color=TEAL,lw=2.2,label='ViERA 预测均值')
        a.set(xticks=[0,4,8,12,16],xticklabels=['07:00','07:40','08:20','09:00','09:40'],
              xlim=(-.45,len(g)-.55),ylim=(-.06*ytop,1.13*ytop),yticks=[0,ytop/4,ytop/2,ytop*.75,ytop],
              xlabel='实际时间（UTC）',ylabel='原始数值')
        a.set_title(f'{lab}   ·   {it} / ch4 / win{win}')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.52,1.03),ncol=2)
    finish(fig,'fig_2_same_time')

def routing(s):
    """并列展示同样偏向统计专家的两次决策。一例误差为零，另一例延续了已反转的高值。"""
    fig,axes=canvas(3.65,.77)
    for a,(it,ch,win,lab) in zip(axes,[(4308,4,146,'（a）历史低值后恢复平稳'),(15556,2,3007,'（b）历史高值后持续回落')]):
        g=s[s.sample_key.str.endswith(f'item{it}__ch{ch}__win{win}')]
        f=g[g.step>0]
        a.axvspan(.5,49,color='#E5F2F0'); a.axvline(.5,c='#82959A',ls=':',lw=.9)
        a.plot(g.step,g.actual_raw,c=INK,lw=1.85,label='实测值')
        a.plot(f.step,f.ViERA_mean_plot_raw,c=TEAL,lw=2.1,ls='--',label='ViERA 预测均值')
        a.plot(f.step,f.TimeFuse_raw,c=ORANGE,lw=1.8,ls='-.',label='TimeFuse 预测')
        a.set_title(lab)
        a.set(xticks=[-95,-72,-48,-24,0,24,48],xlim=(-98,50),xlabel='相对步数',ylabel='原始数值')
        if it==4308:
            a.set(ylim=(-15,445),yticks=[0,100,200,300,384])
            a.text(-45,173,'ViERA 与实测值重合',ha='center',fontsize=10,color=TEAL)
        else:
            a.set(ylim=(-2,65),yticks=[0,15,30,45,60])
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.52,1.017),ncol=3)
    finish(fig,'fig_3_routing')

if __name__=='__main__':
    distribution()
    s=pd.read_csv(DATA/'series.csv')
    matched(s)
    routing(s)
