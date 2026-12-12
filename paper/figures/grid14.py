"""Re-pack a 3x5 grid of per-board result tiles into a 14-tile grid (5+5+4, last row centred),
dropping tile 14 (RF14, a multi-board photo). Column x-positions are those of the original figures.
usage: python paper/figures/grid14.py <in.png> <out.png> [--drop 13]"""
import argparse
import numpy as np
from PIL import Image
X=[0,352,702,1052,1402,1752]
def segs(t):
    a=np.asarray(t.convert('L')).astype(int); r=(a<240).sum(1)>0
    out=[];s=None
    for i,v in enumerate(r):
        if v and s is None: s=i
        if not v and s is not None: out.append([s,i]); s=None
    if s is not None: out.append([s,len(r)])
    m=[out[0]]
    for s,e in out[1:]:
        if s-m[-1][1] <= 6 or (m[-1][1]-m[-1][0])<30: m[-1][1]=e   # join title with its image
        else: m.append([s,e])
    return m
def cells(path):
    im=Image.open(path).convert('RGB'); grid=[[None]*5 for _ in range(3)]
    for c in range(5):
        col=im.crop((X[c],30,X[c+1],im.height)); sg=segs(col)
        sg=[s for s in sg if s[1]-s[0]>100]
        assert len(sg)==3,(c,sg)
        for r,(s,e) in enumerate(sg):
            t=col.crop((0,s,col.width,e)); a=np.asarray(t.convert('L')).astype(int); xs=np.where((a<240).sum(0)>0)[0]
            grid[r][c]=t.crop((xs.min(),0,xs.max()+1,t.height))
    return [g for row in grid for g in row]
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument("src"); ap.add_argument("dst"); ap.add_argument("--drop",type=int,default=13,help="0-based tile index to drop")
args=ap.parse_args(); src,dst=args.src,args.dst
cs=cells(src); cs=[c for k,c in enumerate(cs) if k!=args.drop]
cw=max(c.width for c in cs); g=14
rows=[cs[0:5],cs[5:10],cs[10:14]]; rh=[max(c.height for c in r) for r in rows]
out=Image.new('RGB',(5*cw+4*g,sum(rh)+2*g),'white'); y=0
for r,h in zip(rows,rh):
    tw=len(r)*cw+(len(r)-1)*g; x=(out.width-tw)//2
    for c in r: out.paste(c,(x+(cw-c.width)//2,y)); x+=cw+g
    y+=h+g
out.save(dst); print(dst,out.size)
