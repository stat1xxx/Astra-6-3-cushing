import cv2,numpy as np,json
m=cv2.imread('naip_full.jpg')
s=0.5
sm=cv2.resize(m,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
hsv=cv2.cvtColor(cv2.medianBlur(sm,7),cv2.COLOR_BGR2HSV)
mask=((hsv[...,2]>195)&(hsv[...,1]<85)).astype(np.uint8)
mask=cv2.morphologyEx(cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8)),cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
dt=cv2.distanceTransform(mask,cv2.DIST_L2,5)
mx=cv2.dilate(dt,np.ones((21,21),np.uint8))
pk=np.argwhere((dt==mx)&(dt>=13)&(dt<=70))
cand=sorted([(float(dt[y,x]),x,y) for y,x in pk],reverse=True)
keep=[]
H,W=mask.shape
for r,x,y in cand:
    if any(np.hypot(x-k[0],y-k[1])<(r+k[2])*0.9 for k in keep): continue
    R=int(r*1.7)+2
    if x-R<0 or y-R<0 or x+R>=W or y+R>=H: continue
    p=mask[y-R:y+R+1,x-R:x+R+1]; d=np.hypot(*np.mgrid[-R:R+1,-R:R+1])
    ring=p[(d>r*1.35)&(d<r*1.65)].mean()
    # circularity of the component containing the peak
    if ring>0.35: continue
    keep.append((x,y,r))
print(len(keep))
v=sm.copy()
for x,y,r in keep: cv2.circle(v,(int(x),int(y)),int(r),(0,0,255),3)
json.dump([[x/s,y/s,r/s] for x,y,r in keep],open('tanks_raw.json','w'))
