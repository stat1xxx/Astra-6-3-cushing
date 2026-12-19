import cv2,numpy as np
naip=cv2.imread('naip_full.jpg'); s2m=cv2.imread('s2_mid.jpg'); s2w=cv2.imread('s2_wide.jpg')
def geo_px(img_region,img_size,lon,lat):
    R=img_region;W,H=img_size
    return (lon-R[0])/(R[2]-R[0])*W,(R[3]-lat)/(R[3]-R[1])*H
RM=[-96.95,35.84,-96.58,36.06]
x0,y0=geo_px(RM,(3335,2441),-96.80,35.975);x1,y1=geo_px(RM,(3335,2441),-96.715,35.915)
crop=s2m[int(y0):int(y1),int(x0):int(x1)].astype(np.float32)
ref=cv2.resize(naip,(crop.shape[1],crop.shape[0]),interpolation=cv2.INTER_AREA).astype(np.float32)
mu_s,sd_s=crop.reshape(-1,3).mean(0),crop.reshape(-1,3).std(0)
mu_n,sd_n=ref.reshape(-1,3).mean(0),ref.reshape(-1,3).std(0)
print(mu_s,sd_s,mu_n,sd_n)
def adj(img):
    f=img.astype(np.float32); valid=(img.sum(2)>15)
    o=(f-mu_s)/sd_s*sd_n+mu_n
    o=np.clip(o,0,255).astype(np.uint8); o[~valid]=0; return o
cv2.imwrite('s2_mid_adj.png',adj(s2m)); cv2.imwrite('s2_wide_adj.png',adj(s2w))
