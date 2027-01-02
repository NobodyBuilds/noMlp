"""Draw one set of vector primitives to SVG and a 2x PNG without a GUI backend."""
from functools import lru_cache
from html import escape
from math import hypot
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

INK='#10293D'
MUTED='#435C70'
GRID='#DBE4EA'
PAPER='#FFFFFF'
COLORS={'noMlp':'#007F75','PyTorch':'#D65022','tiny-nn':'#4358C8',
        'Dual-Backend-MLP':'#9B4688','PyTorch SGD':'#B57600','tiny-cuda-nn':'#619100',
        'PyTorch FP16':'#D65022','tiny-cuda-nn kernel':'#548300'}


@lru_cache(None)
def font(size,bold):
    for name in (('segoeuib.ttf','DejaVuSans-Bold.ttf','Arial Bold.ttf') if bold else
                 ('segoeui.ttf','DejaVuSans.ttf','Arial.ttf')):
        try:
            return ImageFont.truetype(name,size*2)
        except OSError:
            pass
    return ImageFont.load_default(size=size*2)


class Figure:
    def __init__(self,title,note,w=1440,h=1270):
        self.w,self.h=w,h
        self.image=Image.new('RGB',(2*w,2*h),PAPER)
        self.d=ImageDraw.Draw(self.image)
        self.svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
                  f'<title>{escape(title)}</title>']
        self.rect(0,0,w,h,PAPER)
        self.rect(48,36,6,63,COLORS['noMlp'])
        self.text(72,52,title,32,True)
        self.text(73,89,note,18,color=MUTED)

    def text(self,x,y,s,size=16,bold=False,color=INK,anchor='l'):
        s=str(s)
        self.d.text((x*2,y*2),s,font=font(size,bold),fill=color,anchor=anchor+'m')
        just={'l':'start','m':'middle','r':'end'}[anchor]
        self.svg.append(f'<text x="{x:.2f}" y="{y:.2f}" fill="{color}" font-size="{size}" '
                        f'font-family="Segoe UI,DejaVu Sans,sans-serif" font-weight="{700 if bold else 400}" '
                        f'text-anchor="{just}" dominant-baseline="central">{escape(s)}</text>')

    def rect(self,x,y,w,h,color):
        self.d.rectangle((x*2,y*2,2*(x+w),2*(y+h)),fill=color)
        self.svg.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{color}"/>')

    def dot(self,x,y,color,r=3):
        self.d.ellipse(((x-r)*2,(y-r)*2,(x+r)*2,(y+r)*2),fill=color)
        self.svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}"/>')

    def line(self,x,y,u,v,color=GRID,width=1,dash=False):
        dist=hypot(u-x,v-y) or .001
        if dash:
            for a in range(0,int(dist)+1,12):
                p,q=a/dist,min(1,(a+7)/dist)
                self.d.line((2*(x+(u-x)*p),2*(y+(v-y)*p),2*(x+(u-x)*q),2*(y+(v-y)*q)),
                            fill=color,width=round(width*2))
        else:
            self.d.line((2*x,2*y,2*u,2*v),fill=color,width=round(width*2))
        style=' stroke-dasharray="7 5"' if dash else ''
        self.svg.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{u:.2f}" y2="{v:.2f}" '
                        f'stroke="{color}" stroke-width="{width}"{style}/>')

    def legend(self,names):
        x=55
        for name in COLORS:
            if name not in names:
                continue
            self.line(x,137,x+34,137,COLORS[name],3)
            self.dot(x+17,137,COLORS[name],4)
            display={'PyTorch':'PyTorch Adam','tiny-nn':'tiny-nn SGD','noMlp':'noMlp Adam'}.get(name,name)
            self.text(x+44,137,display,17,True)
            x+=max(205,70+len(display)*11)

    def save(self,dest):
        self.image.save(dest.with_suffix('.png'),dpi=(300,300),compress_level=4)
        dest.with_suffix('.svg').write_text('\n'.join(self.svg+['</svg>']),encoding='utf8')
