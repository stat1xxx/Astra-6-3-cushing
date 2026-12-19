import cv2,numpy as np,json
m=cv2.imread('naip_full.jpg')
T=json.load(open('tanks_raw.json'))
# neighbor filter
P=np.array([[t[0],t[1]] for t in T]);keep=[]
for i,t in enumerate(T):
    d=np.hypot(*(P-P[i]).T); nb=((d<1000)&(d>0)).sum()
    if nb>=3 and t[2]>=30: keep.append(t)
g=cv2.cvtColor(m,cv2.COLOR_BGR2GRAY)
hsv=cv2.cvtColor(m,cv2.COLOR_BGR2HSV)
out=[]
for x,y,r in keep:
    R0=int(r*1.8);xi,yi=int(x),int(y)
    if xi-R0<0 or yi-R0<0 or xi+R0>=m.shape[1] or yi+R0>=m.shape[0]: continue
    patch=cv2.GaussianBlur(g[yi-R0:yi+R0,xi-R0:xi+R0],(5,5),1.5)
    cs=cv2.HoughCircles(patch,cv2.HOUGH_GRADIENT,dp=1,minDist=5,param1=80,param2=20,minRadius=int(r*1.02),maxRadius=int(r*1.45))
    cx,cy,rr=x,y,r*1.15
    if cs is not None:
        for a,b,c in cs[0]:
            if np.hypot(a-R0,b-R0)<r*0.45: cx,cy,rr=xi-R0+a,yi-R0+b,c;break
    # shadow fraction inside circle
    R=int(rr)
    p=hsv[int(cy)-R:int(cy)+R+1,int(cx)-R:int(cx)+R+1]
    if p.shape[0]!=2*R+1 or p.shape[1]!=2*R+1: continue
    d=np.hypot(*np.mgrid[-R:R+1,-R:R+1]); inn=d<R*0.95
    dark=(p[...,2]<165)[inn].mean()
    out.append(dict(x=float(cx),y=float(cy),r=float(rr),shadow=float(dark)))
sh=np.array([o['shadow'] for o in out])
print(len(out),np.percentile(sh,[5,25,50,75,95]).round(3))
lo,hi=np.percentile(sh,[3,97])
for o in out:
    f=1-(o['shadow']-lo)/(hi-lo); o['fill']=float(np.clip(0.12+0.83*f,0.08,0.96))
json.dump(out,open('tanks.json','w'))
v=cv2.resize(m,None,fx=0.5,fy=0.5,interpolation=cv2.INTER_AREA)
for o in out:
    c=(0,int(255*o['fill']),int(255*(1-o['fill'])))
    cv2.circle(v,(int(o['x']/2),int(o['y']/2)),int(o['r']/2),c,3)
m_per=0.6; cap=sum(np.pi*(o['r']*m_per)**2*14.6*6.29 for o in out)
print('capacity bbl %.1fM'%(cap/1e6), 'stored %.1fM'%(sum(np.pi*(o['r']*m_per)**2*14.6*6.29*o['fill'] for o in out)/1e6))
