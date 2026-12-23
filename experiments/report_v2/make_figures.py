"""Render figures at the intended Word print width, with actual logged values."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]/'Embodied_Intelligence'
FIG=ROOT/'figures'
SEEDS=[17,23,42,73,101]
blue='#315C89'; orange='#BA6533'; teal='#278B87'; gray='#686E75'
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'], 'font.size':10,
    'axes.labelsize':10,'axes.titlesize':11,'legend.fontsize':9.5,'xtick.labelsize':9.5,'ytick.labelsize':9.5,
    'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':300})


def read(path):return json.loads(path.read_text(encoding='utf8'))


def save(fig,name):
    fig.savefig(FIG/name,dpi=360,facecolor='white',pad_inches=0.06)
    plt.close(fig)


def training():
    fig,axes=plt.subplots(2,1,figsize=(6.30,5.30),layout='constrained')
    for ax,name,metric,file,title in [(axes[0],'mixed','val','metrics.json','(a) 混合摩擦接触网络'),(axes[1],'push','validation','push.json','(b) 推障价值网络')]:
        logs=[read(ROOT/'models'/name/str(seed)/file)['history'] for seed in SEEDS]
        epochs=[r['epoch'] for r in logs[0]]
        for key,color,ls,label in [('train',blue,'-','训练集'),(metric,orange,'--','验证集')]:
            data=np.array([[r[key] for r in log] for log in logs]);m=data.mean(0);sd=data.std(0,ddof=1)
            ax.plot(epochs,m,color=color,ls=ls,lw=1.5,label=label)
            ax.fill_between(epochs,np.maximum(0,m-sd),m+sd,color=color,alpha=.17)
        ax.set(xlabel='训练轮次（轮）',ylabel='损失' if name=='mixed' else '均方误差',title=title)
        ax.grid(axis='y',alpha=.18);ax.legend(loc='upper right',frameon=False)
    save(fig,'training.png')


def comparison(stats):
    fig,axes=plt.subplots(2,1,figsize=(6.30,6.10),layout='constrained')
    labels=['常规模仿','常规风险','混合风险','规则复测','固定最强','随机选档']
    keys=['imitation','risk','mixed','active','strongest','random_grip'];x=np.arange(len(keys)); ax=axes[0]
    for i,(reg,color,hatch) in enumerate([('normal',blue,'//'),('slippery',orange,'..')]):
        m=[];sd=[]
        for key in keys:
            v=stats['fixed'][key]
            if key in keys[:3]:m.append(v[reg+'_rate']['mean']*100);sd.append(v[reg+'_rate']['sd']*100)
            else:m.append(v[reg]['rate']*100);sd.append(0)
        bars=ax.bar(x+(i-.5)*.35,m,width=.35,color=color,edgecolor='#303030',linewidth=.6,hatch=hatch,label='常规摩擦' if i==0 else '低摩擦')
        ax.errorbar(x[:3]+(i-.5)*.35,m[:3],yerr=sd[:3],fmt='none',ecolor='black',capsize=3,lw=.9)
    ax.set(xticks=x,xticklabels=labels,ylabel='交付率（%）',ylim=(0,125),title='(a) 固定工位交付，学习策略5种子均值±标准差')
    ax.legend(frameon=False,ncol=2,loc='upper center');ax.grid(axis='y',alpha=.18)
    ax=axes[1];keys=['no_push','rule','network','random_push'];labels=['原策略','几何规则','学习推障','随机可行推移'];x=np.arange(4)
    for i,(key,label,col,hatch) in enumerate(zip(keys,labels,[gray,blue,teal,orange],['xx','//','..','\\\\'])):
        v=stats['drag'][key]['fresh'];y=100*v['rate'];low,high=np.array(v['wilson'])*100
        ax.bar(i,y,color=col,hatch=hatch,width=.65,edgecolor='#303030',linewidth=.6)
        ax.errorbar(i,y,yerr=[[y-low],[high-y]],fmt='none',ecolor='black',capsize=4,lw=1)
        ax.text(i,high+1.4,f"{v['success']}/{v['n']}",ha='center',fontsize=9.5)
    ax.set(xticks=x,xticklabels=labels,ylabel='交付率（%）',ylim=(0,110),title='(b) 120个新横移布局，Wilson 95%置信区间');ax.grid(axis='y',alpha=.18)
    save(fig,'comparison.png')


def traces():
    s=read(ROOT.parent/'validation.json')['cases'];group=[v for v in s['probe']['data']['samples'] if v['i']==2]
    fig,axes=plt.subplots(1,2,figsize=(6.30,2.77),layout='constrained')
    for i,sample in enumerate(group):
        a=np.asarray(sample['trace']);label='增强复测' if sample['accepted'] else '首次轻夹'
        for k in (1,2):axes[k-1].plot(np.arange(len(a))/25,a[:,k],color=[orange,teal][i],ls=['--','-'][i],lw=1.6,label=label)
    for ax,label in zip(axes,['净力 (N)','离桌高度 (mm)']):
        ax.set(xlabel='采样时间 (s)',ylabel=label);ax.grid(axis='y',alpha=.18);ax.legend(frameon=False,loc='upper left')
    save(fig,'probe_trace.png')
    d=s['dual']['data'];fr=np.array([x['frame'] for x in d['samples']]);t=np.array([x['t'] for x in d['samples']])
    fig,axes=plt.subplots(1,2,figsize=(6.30,3.36),layout='constrained')
    for i,col,label,ls in [(0,orange,'A盒','--'),(1,blue,'B盒','-'),(7,teal,'便签',':')]:
        xy=fr[:,12+7*i:14+7*i]*1000
        axes[0].plot(xy[:,0],xy[:,1],c=col,lw=1.6,ls=ls,label=label)
        axes[0].scatter(*xy[0],s=35,c=col,marker='o',edgecolor='white',zorder=4);axes[0].scatter(*xy[-1],s=45,c=col,marker='x',zorder=4)
    axes[0].scatter([0,-115,115],[-205]*3,s=42,marker='s',facecolors='none',edgecolors=gray,label='交付点')
    axes[0].set(xlabel='桌面横坐标 (mm)',ylabel='桌面纵坐标 (mm)',xlim=(-355,355),ylim=(-290,290),title='(a) 物体平面轨迹');axes[0].set_aspect('equal');axes[0].legend(frameon=False,ncol=2,loc='upper center',columnspacing=.65)
    for i,col,label,ls in [(0,orange,'左臂','--'),(1,blue,'右臂','-')]:
        hand=np.array([r['hands'][i][:3] for r in d['samples']])*1000;axes[1].plot(t,hand[:,2],c=col,lw=1.5,ls=ls,label=label)
    first=True
    for ev in d['events']:
        if '干预 ' in ev['message']:
            axes[1].axvline(ev['t'],c=gray,ls=':',lw=1.2,label='干扰' if first else None);first=False
    axes[1].set(xlabel='物理时间 (s)',ylabel='末端高度 (mm)',title='(b) 双臂高度');axes[1].legend(frameon=False);axes[1].grid(axis='y',alpha=.18)
    save(fig,'dual_validation.png')


def sensitivity(stats):
    fig,axes=plt.subplots(3,2,figsize=(6.30,6.40),layout='constrained')
    names=[('weight','未知程度权重（冷启动）'),('weight_repeated','未知程度权重（含先验）'),('lift','试提高度 (mm)'),('height','离桌阈值 (mm)'),('force','净力阈值 (N)'),('risk_threshold','风险阈值')]
    for i,(ax,(key,title)) in enumerate(zip(axes.ravel(),names)):
        rr=stats['sensitivity'][key];x=[r['value'] for r in rr];p=[r['rate']*100 for r in rr];q=[r['probes']/r['n'] for r in rr]
        ax.plot(x,p,'o-',color=blue,lw=1.4,ms=4,label='交付率');ax.set_xticks(x);ax.set_title(title,pad=4)
        ax.set_ylim(max(0,min(p)-8),min(105,max(p)+8));ax.set_ylabel('交付率 (%)',color=blue);ax.tick_params(axis='y',labelcolor=blue)
        twin=ax.twinx();twin.spines['right'].set_visible(True);twin.plot(x,q,'s--',color=orange,lw=1.4,ms=4,label='试提次数');twin.set_ylim(max(0,min(q)-.3),max(q)+.3);twin.set_ylabel('次/轮',color=orange);twin.tick_params(axis='y',labelcolor=orange)
        ax.grid(axis='y',alpha=.15)
    save(fig,'sensitivity.png')


def screenshots():
    # Crops use pixel boundaries from the actual stored screenshots. The labels
    # explain the cropped elements and do not alter application text or data.
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',31)
    tiny=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',26)
    def piece(im,box,width):
        im=im.crop(tuple(round(x*1.44) for x in box)).convert('RGB')
        return im.resize((width,round(im.height*width/im.width)),Image.Resampling.LANCZOS)
    def compose(name,out,main,panels,labels):
        src=Image.open(REPO/'docs'/name)
        left=piece(src,main,840);right=piece(src,panels[0],560);bottom=piece(src,panels[1],1400)
        top=max(left.height,right.height)+58
        canvas=Image.new('RGB',(1440,top+bottom.height+70),'white');draw=ImageDraw.Draw(canvas)
        draw.text((10,7),labels[0],font=font,fill='#263746');canvas.paste(left,(10,51))
        draw.text((866,7),labels[1],font=tiny,fill='#263746');canvas.paste(right,(866,51))
        draw.text((10,top+8),labels[2],font=font,fill='#263746');canvas.paste(bottom,(20,top+55))
        canvas.save(FIG/out)
    compose('dual-delivery.png','dual_delivery_crop.png',(30,185,613,638),[(637,277,957,447),(637,479,957,530)],['双臂任务执行场景','载荷辨识与复扫','关键干预记录（放大）'])
    compose('auto-push.png','auto_push_crop.png',(30,113,613,560),[(637,389,956,548),(637,613,956,662)],['自主推障场景','夹持区风险及当前判断','清障决策记录（放大）'])


if __name__=='__main__':
    stats=read(ROOT/'results.json');training();comparison(stats);traces();sensitivity(stats);screenshots()
