import sys,io,json,math,requests
from concurrent.futures import ThreadPoolExecutor
from PIL import Image,ImageDraw
kind,out=sys.argv[1],sys.argv[2]; names=sys.argv[3:]
d=json.load(open(f'work/{kind}.json',encoding='utf-8'))
def g(n):
    try:
        r=requests.get(d[n]['thumbnail_url'].split('?')[0]+'?width=230&height=230',headers={'User-Agent':'asset-preview'},timeout=20)
        return n,Image.open(io.BytesIO(r.content)).convert('RGBA')
    except Exception as e: return n,None
R=list(ThreadPoolExecutor(8).map(g,names)); C=7
W=Image.new('RGB',(C*235,math.ceil(len(R)/C)*250),(90,90,90)); D=ImageDraw.Draw(W)
for i,(n,im) in enumerate(R):
    x,y=i%C*235,i//C*250
    if im: im.thumbnail((230,230)); W.paste(im,(x,y),im)
    D.text((x+4,y+234),n,fill='white')
W.save(out)
