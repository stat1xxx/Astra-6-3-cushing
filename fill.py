import cv2,numpy as np,json
m=cv2.imread('naip_full.jpg');hsv=cv2.cvtColor(cv2.medianBlur(m,5),cv2.COLOR_BGR2HSV)
T=json.load(open('tanks.json'));out=[]
for o in T:
    R=int(o['r']*1.35);x,y=int(o['x']),int(o['y'])
    p=hsv[y-R:y+R+1,x-R:x+R+1]
    if p.shape[:2]!=(2*R+1,2*R+1): continue
    d=np.hypot(*np.mgrid[-R:R+1,-R:R+1]); roof=(p[...,2]>190)&(p[...,1]<85)
    fin=roof[d<o['r']*0.9].mean(); ring=roof[(d>o['r']*1.12)&(d<o['r']*1.32)].mean()
    iv=np.median(p[...,2][d<o['r']*0.8]); rv=np.median(p[...,2][(d>o['r']*1.12)&(d<o['r']*1.32)])
    if fin>0.6 and iv>=213 and iv-rv>=22: out.append(o)
print(len(T),len(out))
# rescale fills to total 23.4M
m_per=0.6
cap=np.array([np.pi*(o['r']*m_per)**2*14.6*6.29 for o in out]); f=np.array([o['fill'] for o in out])
lo=0;hi=3
for _ in range(60):
    k=(lo+hi)/2; tot=(cap*np.clip(0.07+(f-0.12)*k,0.06,0.95)).sum()
    if tot>24.31e6: hi=k
    else: lo=k
f2=np.clip(0.07+(f-0.12)*k,0.06,0.95)
for o,c,ff in zip(out,cap,f2): o['cap']=float(c);o['fill']=float(ff)
print('k',k,'total %.2fM cap %.1fM'%((cap*f2).sum()/1e6,cap.sum()/1e6), np.percentile(f2,[10,50,90]).round(2))
json.dump(out,open('tanks_f.json','w'))
