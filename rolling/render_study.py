"""Typeset the three Markdown sections on A4 using local fonts and Matplotlib."""
import os
import sys
from pathlib import Path
import re
from fontTools.ttLib import TTFont
from PIL import ImageFont
ROOT = Path(__file__).resolve().parents[1]
os.environ['MPLCONFIGDIR'] = str(ROOT/'tmp/mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

DIR = ROOT/'reports'
broad = '--broad' in sys.argv
stem = '美股配对筛选研究_日成交额500万美元' if broad else '美股配对筛选研究'
highlight = [['距离','20'],['距离','100']] if broad else [['协整','200'],['距离','100']]
TMP = ROOT/'tmp/pdfs'
TMP.mkdir(exist_ok=True,parents=True)
W,H = 595,842
X = 39
B = W-2*X
ink,muted,teal,shade = '#142e44','#445c70','#006a65','#ebf5f3'
faces=[]
for weight in ['Light','Medium']:
    dest = TMP/(weight+'.ttf')
    local = ROOT/'fonts'/(weight+'.ttf')
    if local.exists():
        faces.append(str(local))
        continue
    from matplotlib.font_manager import findfont
    collection = findfont(FontProperties(family='Heiti SC', weight=weight.lower()), fallback_to_default=False)
    TTFont(collection,fontNumber=1).save(dest)
    faces.append(str(dest))
plt.rcParams['pdf.fonttype']=42
fonts=[ImageFont.truetype(p,size=100) for p in faces]


def width(s,size,b=0):
    return fonts[b].getlength(s)*size/100


def lines(s,size,w,b=0):
    line=''
    for token in re.findall(r'[A-Za-z0-9]+(?:[.\-–][0-9A-Za-z]+)*%?|.',s):
        if width(line+token,size,b)>w-5 and token not in '），、。％%；：”？】！ ':
            if line.endswith(('（','“','[')):
                token=line[-1]+token
                line=line[:-1]
            yield line.strip()
            line=''
        line+=token
    if line.strip():
        yield line.strip()


def txt(x,y,s,size=10,b=0,c=ink,align='left'):
    fig.text(x/W,1-y/H,s,color=c,fontproperties=FontProperties(fname=faces[b],size=size),
             va='top',ha=align)


def rect(x,y,w,h,c):
    fig.add_artist(Rectangle((x/W,1-(y+h)/H),w/W,h/H,transform=fig.transFigure,
                              color=c,lw=0,zorder=-1))


def draw(blocks,n,fs):
    y=52
    for block in blocks:
        if block.startswith('# '):
            txt(X,y,block[2:],21,1)
            y+=35
        elif block.startswith('## '):
            txt(X,y+3,block[3:],13.3,1,teal)
            y+=24
        elif block.startswith('|'):
            rows = [list(map(str.strip,s.strip('|').split('|'))) for s in block.splitlines()]
            rows.pop(1)
            font=9.4 if n!=3 else 9.1
            span=[max(width(x,font,1) for x in col)+12 for col in zip(*rows)]
            while sum(span)>B and n!=1:
                font -= .1
                span=[max(width(x,font,1) for x in col)+12 for col in zip(*rows)]
            assert font>=8, (font,span)
            extra = (B-sum(span))/len(span)
            widths = [80,B-80] if n==1 else [i+extra for i in span]
            rh = 18 if n!=3 else 17.5
            for i,r in enumerate(rows):
                focus = (n==3 and r[-1]=='是') or (n==2 and r[:2] in highlight)
                fill = '#ccebe6' if focus else ('#edf4f6' if i%2 else '#f6f9fa')
                rect(X,y,B,rh,ink if i==0 else fill)
                x=X
                for j,s in enumerate(r):
                    align='left' if j==0 or n==1 or (n==3 and j<=2) else 'right'
                    txt(x+7 if align=='left' else x+widths[j]-7,y+(rh-font)/2-0.25,s,font,
                        int(i==0),'white' if not i else ink,align)
                    x+=widths[j]
                y+=rh
            y+=10
        elif block.startswith('!['):
            cap,path = re.match(r'!\[(.+?)\]\((.+)\)',block).groups()
            img = plt.imread(DIR/path)
            size = B*img.shape[0]/img.shape[1]
            ax = fig.add_axes([X/W,1-(y+size)/H,B/W,size/H])
            ax.imshow(img)
            ax.set_axis_off()
            y+=size+4
            for line in lines(cap,8.8,B):
                txt(X,y,line,8.8,0,muted)
                y+=12
            y+=7
        else:
            lead=block.startswith('**')
            body=block.replace('**','')

            step=fs*1.49
            pad=10 if lead else 0
            group=list(lines(body,fs,B-2*pad,int(lead)))
            if lead:
                rect(X,y,B,len(group)*step+11,shade)
                rect(X,y,2.8,len(group)*step+11,teal)
                y+=7
            for line in group:
                txt(X+pad,y,line,fs,int(lead))
                y+=step
            y+=12 if lead else 8
    return y


pages = (DIR/(stem+'.md')).read_text().strip().split('\n---\n')
with PdfPages(DIR/(stem+'.pdf'),metadata={'Title':stem if broad else '美股配对筛选与样本外收敛研究'}) as pdf:
    for n,page in enumerate(pages,1):
        for fs in [11.2,11,10.8,10.6,10.4,10.2,10,9.8,9.6,9.4,9.2,9.0,8.8]:
            fig=plt.figure(figsize=(W/72,H/72))
            txt(X,22,'MSDM 6980    /    PAIRS TRADING',9,1,teal)
            txt(W-X,22,['数据与方法','候选池规模','最新配对名单'][n-1],9,1,muted,'right')
            rect(X,38,B,.7,'#b0c3ca')
            rect(X,800,B,.7,'#b0c3ca')
            txt(X,809,'统计套利研究     /     日度配对筛选',8.6,0,muted)
            txt(W-X,809,f'{n:02}    /    03',8.6,1,teal,'right')
            y=draw(page.strip().split('\n\n'),n,fs)
            if y<799:
                break
            plt.close(fig)
        print(n,fs,y)
        assert y<799
        pdf.savefig(fig,dpi=200)
        plt.close(fig)
for face in faces:
    if Path(face).parent == TMP:
        Path(face).unlink()
