import cv2,numpy as np,json,math,sys,cairocffi as cairo
W,H=1920,1080;FPS=30;DUR=21.0
NX,NY=12768,11096
def L2W(lon,lat): return ((lon+96.80)/0.085*NX,(35.975-lat)/0.06*NY)
naip=cv2.imread('naip_full.jpg')
def pyr(img,n):
    P=[img]
    for _ in range(n): P.append(cv2.pyrDown(P[-1]))
    return P
def src(img,region,levels):
    h,w=img.shape[:2];R=region
    ax=(0.085/NX)/((R[2]-R[0])/w); ay=(0.06/NY)/((R[3]-R[1])/h)
    bx=(-96.80-R[0])/(R[2]-R[0])*w; by=(R[3]-35.975)/(R[3]-R[1])*h
    return dict(P=pyr(img,levels),ax=ax,ay=ay,bx=bx,by=by)
SN=dict(P=pyr(naip,5),ax=1.0,ay=1.0,bx=0.0,by=0.0)
_fm=np.zeros((NY//16,NX//16),np.float32);_fm[40:-40,40:-40]=1;_fm=cv2.GaussianBlur(_fm,(0,0),18)
SF=dict(P=[_fm],ax=1/16,ay=1/16,bx=0.0,by=0.0)
SM=src(cv2.imread('s2_mid_adj.png'),[-96.95,35.84,-96.58,36.06],3)
SWD=src(cv2.imread('s2_wide_adj.png'),[-97.40,35.50,-96.10,36.36],2)
T=json.load(open('tanks_f.json'))
HERO=T[61]
TOTAL=sum(o['cap']*o['fill'] for o in T); CAP=sum(o['cap'] for o in T); NT=len(T)
def warp(S,cx,cy,ww):
    k=W/ww; x0=cx-ww/2; y0=cy-ww*H/W/2
    L=max(0,min(len(S['P'])-1,int(math.floor(math.log2(max(1e-9,S['ax']/k))))))
    sc=2**L
    M=np.float32([[k*sc/S['ax'],0,-(S['bx']/S['ax']+x0)*k],[0,k*sc/S['ay'],-(S['by']/S['ay']+y0)*k]])
    up=k*sc/S['ax']
    return cv2.warpAffine(S['P'][L],M,(W,H),flags=cv2.INTER_CUBIC if up>1.3 else cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
def ss(a,b,x):
    t=min(1,max(0,(x-a)/(b-a)));return t*t*(3-2*t)
def ease(t): t=min(1,max(0,t)); return 4*t*t*t if t<.5 else 1-(-2*t+2)**3/2
def lerp(a,b,t): return a+(b-a)*t
def lerplog(a,b,t): return math.exp(lerp(math.log(a),math.log(b),t))
def base(cx,cy,ww):
    img=warp(SWD,cx,cy,ww)
    if ww<140000:
        m=warp(SM,cx,cy,ww); v=m.sum(2)>20; img[v]=m[v]
    a=1-ss(15000,26000,ww)
    if a>0:
        n=warp(SN,cx,cy,ww)
        if a>=1 and ww<12000: img=n
        else:
            fm=(warp(SF,cx,cy,ww)*a)[...,None]
            img=(img.astype(np.float32)*(1-fm)+n.astype(np.float32)*fm).astype(np.uint8)
    return img
# ---------- camera ----------
HUB=(9576,6544); C0=(-2600,HUB[1]-1200)
RIGHT=L2W(-96.686,0)[0]
def camera(t):
    if t<3.4:
        u=ease(t/3.4); ww=lerplog(38000,6200,u)
        cx=lerp(C0[0],HUB[0],u); cy=lerp(C0[1],HUB[1],u)
    elif t<6.9:
        u=(t-3.4)/3.5; ww=lerp(6200,5400,u); cx,cy=HUB[0]-200*u,HUB[1]-150*u
    elif t<11.6:
        u=ease((t-6.9)/1.5); h=(HERO['x'],HERO['y'])
        s=(HUB[0]-200,HUB[1]-150)
        ww=lerplog(5400,600,u)*(1-0.08*ss(8.4,11.6,t)); cx=lerp(s[0],h[0],u); cy=lerp(s[1],h[1],u)
    else:
        u=ease((t-11.6)/1.7); h=(HERO['x'],HERO['y']); e=(8250,5950)
        ww=lerplog(550,8300,u)*(1+0.02*ss(13.3,DUR,t)); cx=lerp(h[0],e[0],u); cy=lerp(h[1],e[1],u)
    cx=min(cx,RIGHT-ww/2)
    return cx,cy,ww
def w2o(cam,x,y):
    cx,cy,ww=cam;k=W/ww;return ((x-cx+ww/2)*k,(y-cy+ww*H/W/2)*k)
# ---------- drawing ----------
CY=(0,0.898,1.0); AMB=(1,0.72,0.16); RED=(1,0.25,0.25); WHITE=(1,1,1)
MONO='DejaVu Sans Mono'; SANS='Inter'
def txt(c,s,x,y,size,col=WHITE,a=1,font=SANS,bold=True,anchor='l',shadow=True):
    c.select_font_face(font,cairo.FONT_SLANT_NORMAL,cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    c.set_font_size(size); e=c.text_extents(s)
    if anchor=='c': x-=e[4]/2
    elif anchor=='r': x-=e[4]
    if shadow:
        c.set_source_rgba(0,0,0,0.65*a)
        for dx,dy in((2,2),(0,2),(2,0)): c.move_to(x+dx,y+dy);c.show_text(s)
    c.set_source_rgba(*col,a);c.move_to(x,y);c.show_text(s);c.new_path();return e[4]
def panel(c,x,y,w,h,a=1,alpha=0.62):
    c.set_source_rgba(0.02,0.05,0.08,alpha*a);c.rectangle(x,y,w,h);c.fill()
    c.set_source_rgba(*CY,0.9*a);c.set_line_width(2);c.move_to(x,y+18);c.line_to(x,y);c.line_to(x+18,y);c.stroke()
    c.move_to(x+w-18,y+h);c.line_to(x+w,y+h);c.line_to(x+w,y+h-18);c.stroke()
def fillcol(f):
    if f<0.5: return (1,0.25+0.95*f,0.25)
    return (1-1.4*(f-0.5),0.72+0.4*(f-0.5),0.3)
def hud(c,t,cam):
    cx,cy,ww=cam
    lon=-96.80+cx/NX*0.085; lat=35.975-cy/NY*0.06
    a=ss(0.0,0.4,t)*(1-ss(16.3,16.9,t))
    panel(c,40,36,530,92,a)
    txt(c,'ASTRA 6.3',62,76,30,CY,a,MONO)
    txt(c,'ORBITAL ANALYSIS · LIVE',252,76,20,WHITE,0.8*a,MONO,False)
    txt(c,f'{abs(lat):.4f}°N  {abs(lon):.4f}°W',62,110,22,WHITE,0.9*a,MONO,False)
    gsd=ww*0.6/W
    txt(c,f'FOV {ww*0.6/1000:5.2f} km  ·  GSD {gsd:4.2f} m',W-50,76,22,WHITE,0.85*a,MONO,False,'r')
    txt(c,'SRC  USDA NAIP / ESA SENTINEL-2',W-50,108,18,WHITE,0.55*a,MONO,False,'r')
    # crosshair corners
    c.set_source_rgba(*CY,0.35*a);c.set_line_width(2)
    for (x,y,dx,dy) in((30,30,1,1),(W-30,30,-1,1),(30,H-30,1,-1),(W-30,H-30,-1,-1)):
        c.move_to(x,y+dy*40);c.line_to(x,y);c.line_to(x+dx*40,y);c.stroke()
    # scale bar
    m=200 if ww*0.6<6000 else 1000 if ww*0.6<30000 else 10000
    if ww*0.6<1500: m=50
    px=m/(ww*0.6)*W
    if t<12.8:
        y=H-58;x=W-60-px
        c.set_source_rgba(1,1,1,0.85*a);c.set_line_width(3);c.move_to(x,y);c.line_to(x+px,y);c.stroke()
        for xx in(x,x+px): c.move_to(xx,y-8);c.line_to(xx,y+8);c.stroke()
        txt(c,(f'{m//1000} km' if m>=1000 else f'{m} m'),x+px/2,y-16,20,WHITE,0.85*a,MONO,False,'c')
def overlay(t,cam,bg):
    surf=cairo.ImageSurface(cairo.FORMAT_ARGB32,W,H);c=cairo.Context(surf)
    hud(c,t,cam)
    # --- intro title
    a=ss(0.3,0.8,t)*(1-ss(2.9,3.4,t))
    if a>0:
        txt(c,'CUSHING, OKLAHOMA, USA',W/2,H-190,78,WHITE,a,SANS,True,'c')
        txt(c,'the tank farm where the price of WTI oil is set',W/2,H-138,34,WHITE,0.85*a,SANS,False,'c')
        # target marker
        hx,hy=w2o(cam,*HUB); pr=30+12*math.sin(t*6)
        c.set_source_rgba(*CY,a);c.set_line_width(3);c.arc(hx,hy,pr,0,2*math.pi);c.stroke()
        c.arc(hx,hy,6,0,2*math.pi);c.fill()
    # --- scan + detections
    if 3.4<=t<11.6:
        sx=lerp(-60,W+60,ss(3.6,5.9,t))
        fade=1-ss(7.0,7.6,t)
        if 3.6<t<6.0:
            g=cairo.LinearGradient(sx-160,0,sx,0);g.add_color_stop_rgba(0,*CY,0);g.add_color_stop_rgba(1,*CY,0.28)
            c.set_source(g);c.rectangle(sx-160,0,160,H);c.fill()
            c.set_source_rgba(*CY,0.95);c.set_line_width(3);c.move_to(sx,0);c.line_to(sx,H);c.stroke()
        n=0
        for i,o in enumerate(T):
            x,y=w2o(cam,o['x'],o['y']);r=o['r']*W/cam[2]
            if x<-r or x>W+r or y<-r or y>H+r: continue
            if x<sx:
                n+=1
                age=t-(3.6+ (x+60)/(W+120)*2.3*1.0)
                g=ss(0,0.25,age); rr=r*(1.5-0.5*g)
                al=g*(fade if o is not HERO else 1)
                if al<=0: continue
                c.set_source_rgba(*CY,0.95*al);c.set_line_width(2.5);c.arc(x,y,rr,0,2*math.pi);c.stroke()
                c.set_source_rgba(*CY,0.12*al);c.arc(x,y,rr,0,2*math.pi);c.fill()
        cnt=int(NT*ss(3.6,5.9,t))
        a=ss(3.6,3.9,t)*(1-ss(7.0,7.5,t))
        if a>0:
            panel(c,40,H-170,520,120,a)
            txt(c,'OIL TANKS DETECTED',64,H-128,24,WHITE,0.8*a,MONO,False)
            txt(c,f'{cnt}',64,H-72,60,CY,a,MONO)
            txt(c,'floating-roof · fixed-roof',220,H-80,22,WHITE,0.6*a,MONO,False)
    # --- hero analysis
    if 7.8<t<12.4:
        A=ss(8.1,8.5,t)*(1-ss(11.7,12.2,t))
        hx,hy=w2o(cam,HERO['x'],HERO['y']); hr=HERO['r']*W/cam[2]
        if A>0:
            c.set_source_rgba(*CY,A);c.set_line_width(4);c.arc(hx,hy,hr,0,2*math.pi);c.stroke()
            # ticks
            for k in range(36):
                an=k*math.pi/18;l=14 if k%9==0 else 7
                c.move_to(hx+math.cos(an)*(hr+6),hy+math.sin(an)*(hr+6));c.line_to(hx+math.cos(an)*(hr+6+l),hy+math.sin(an)*(hr+6+l));c.stroke()
            px=hx+hr+70;py=hy-hr+20
            panel(c,px,py-50,560,104,A)
            txt(c,'TANK #061 · FLOATING ROOF',px+22,py-6,28,CY,A,MONO)
            txt(c,f'Ø {2*HERO["r"]*0.6:.1f} m  ·  WALL 14.6 m',px+22,py+34,24,WHITE,0.85*A,MONO,False)
        B=ss(8.7,9.2,t)*(1-ss(11.7,12.2,t))
        if B>0:
            # sun arrow from upper-left
            ang=math.radians(205)  # direction toward tank from sun (screen)
            sx0,sy0=hx-hr*1.9,hy-hr*1.35
            c.set_source_rgba(*AMB,B);c.set_line_width(4)
            ex,ey=hx-hr*1.08,hy-hr*0.62
            c.move_to(sx0,sy0);c.line_to(ex,ey);c.stroke()
            an=math.atan2(ey-sy0,ex-sx0)
            c.move_to(ex,ey);c.line_to(ex-22*math.cos(an-0.4),ey-22*math.sin(an-0.4));c.line_to(ex-22*math.cos(an+0.4),ey-22*math.sin(an+0.4));c.close_path();c.fill()
            c.arc(sx0,sy0,16,0,2*math.pi);c.fill()
            for k in range(8):
                q=k*math.pi/4;c.move_to(sx0+math.cos(q)*24,sy0+math.sin(q)*24);c.line_to(sx0+math.cos(q)*34,sy0+math.sin(q)*34);c.stroke()
            txt(c,f'SUN  AZ 255°  ELEV {EL:.0f}°',sx0-20,sy0-50,26,AMB,B,MONO)
        Cc=ss(9.5,10.0,t)*(1-ss(11.7,12.2,t))
        if Cc>0:
            # measurement across crescent along horizontal through center
            x1=hx-hr; x2=x1+SHL*W/cam[2]; yy=hy+hr*0.05
            c.set_source_rgba(*RED,Cc);c.set_line_width(3)
            c.move_to(x1,yy);c.line_to(x2,yy);c.stroke()
            for xx in(x1,x2): c.move_to(xx,yy-12);c.line_to(xx,yy+12);c.stroke()
            txt(c,f'SHADOW {SHL*0.6:.1f} m',x1-30,yy+48,26,RED,Cc,MONO,True,'l')
            px=hx+hr+70;py=hy+70
            panel(c,px,py-46,560,150,Cc)
            txt(c,f'ROOF DROP  {DROP:.1f} m  of 14.6 m',px+22,py-4,26,WHITE,0.9*Cc,MONO,False)
            D=ss(10.2,10.7,t)*(1-ss(11.7,12.2,t))
            f=HERO['fill']*ss(10.2,10.9,t)
            txt(c,f'FILL {f*100:.0f}%',px+22,py+60,52,fillcol(HERO['fill']),max(D,0.001),MONO)
            txt(c,f'{HERO["cap"]*HERO["fill"]/1000:,.0f}k bbl',px+300,py+56,30,WHITE,0.85*D,MONO,False)
    # --- all tanks fill
    if t>=13.0:
        F=ss(13.0,13.3,t)*(1-ss(16.4,16.9,t))
        hxw,hyw=HERO['x'],HERO['y']
        rev=0.0
        for o in T:
            x,y=w2o(cam,o['x'],o['y']);r=o['r']*W/cam[2]
            d=math.hypot(o['x']-hxw,o['y']-hyw)
            st=13.1+d/9000*2.0; g=ss(st,st+0.35,t)
            rev+=o['cap']*o['fill']*ss(st,st+0.35,t)
            if g<=0 or F<=0: continue
            if x<-r or x>W+r or y<-r or y>H+r: continue
            col=fillcol(o['fill'])
            c.set_source_rgba(0,0,0,0.35*F*g);c.set_line_width(4.5);c.arc(x,y,r+2,0,2*math.pi);c.stroke()
            c.set_source_rgba(*col,0.95*F*g);c.set_line_width(4.5)
            c.arc(x,y,r+2,-math.pi/2,-math.pi/2+2*math.pi*o['fill']*g);c.stroke()
            c.set_source_rgba(*col,0.22*F*g);c.arc(x,y,r,0,2*math.pi);c.fill()
            if r>11: txt(c,f'{o["fill"]*100:.0f}',x,y+6,16 if r<17 else 19,WHITE,F*g,MONO,True,'c')
        a=ss(13.0,13.4,t)*(1-ss(16.4,16.9,t))
        if a>0:
            panel(c,40,H-230,640,190,a,0.88)
            txt(c,'CUSHING CRUDE IN STORAGE',64,H-188,24,WHITE,0.8*a,MONO,False)
            txt(c,f'{rev/1e6:6.2f}M bbl',64,H-118,66,CY,a,MONO)
            txt(c,f'{NT} tanks · capacity {CAP/1e6:.1f}M bbl · {rev/CAP*100:4.1f}% full',64,H-68,22,WHITE,0.75*a,MONO,False)
            # legend
            lx=W-420;ly=H-110
            panel(c,lx-20,ly-50,400,90,a,0.6)
            for k in range(100):
                c.set_source_rgba(*fillcol(k/100),a);c.rectangle(lx+k*3.4,ly-14,3.6,16);c.fill()
            txt(c,'EMPTY',lx,ly+28,18,WHITE,0.8*a,MONO,False);txt(c,'FULL',lx+340,ly+28,18,WHITE,0.8*a,MONO,False,'r')
            txt(c,'TANK FILL LEVEL',lx,ly-24,18,WHITE,0.8*a,MONO,False)
    # --- final card
    if t>=16.6:
        a=ss(16.6,17.1,t)
        cx0=W/2-760;cy0=150
        txt(c,'ASTRA 6.3  vs  EIA',W/2,cy0+30,40,CY,a,MONO,True,'c')
        b1=ss(17.0,17.4,t);b2=ss(17.6,18.0,t)
        panel(c,cx0,cy0+70,700,250,b1,0.78)
        txt(c,'ASTRA 6.3 · SATELLITE READ',cx0+30,cy0+118,24,WHITE,0.8*b1,MONO,False)
        txt(c,'MON 08:14 UTC',cx0+30,cy0+156,24,AMB,0.9*b1,MONO,False)
        txt(c,f'{TOTAL/1e6:.2f}M bbl',cx0+30,cy0+262,76,CY,b1,MONO)
        panel(c,cx0+820,cy0+70,700,250,b2,0.78)
        txt(c,'EIA WEEKLY STOCKS · CUSHING',cx0+850,cy0+118,24,WHITE,0.8*b2,MONO,False)
        txt(c,'WED 10:30 ET',cx0+850,cy0+156,24,AMB,0.9*b2,MONO,False)
        txt(c,f'{EIA:.1f}M bbl',cx0+850,cy0+262,76,WHITE,b2,MONO)
        b3=ss(18.3,18.7,t)
        txt(c,f'Δ {abs(TOTAL/1e6-EIA)/EIA*100:.1f}%   ·   48 HOURS EARLIER',W/2,cy0+400,44,WHITE,b3,MONO,True,'c')
        # chart
        b4=ss(18.6,19.0,t)
        if b4>0:
            x0,y0,cw,ch=W/2-600,cy0+450,1200,240
            panel(c,x0-20,y0-20,cw+40,ch+60,b4,0.7)
            pts=CHART;n=len(pts);prog=ss(18.7,20.3,t)
            lo,hi=min(pts),max(pts)
            c.set_source_rgba(1,1,1,0.18*b4);c.set_line_width(1)
            for k in range(5): yy=y0+k*ch/4;c.move_to(x0,yy);c.line_to(x0+cw,yy);c.stroke()
            ia=int(n*0.34);ie=int(n*0.80)
            for (ii,lab,col) in((ia,'ASTRA READ',CY),(ie,'EIA PRINT',AMB)):
                xx=x0+ii/(n-1)*cw
                if ii/(n-1)<=prog:
                    c.set_source_rgba(*col,0.9*b4);c.set_dash([8,6]);c.set_line_width(2);c.move_to(xx,y0);c.line_to(xx,y0+ch);c.stroke();c.set_dash([])
                    txt(c,lab,xx+8,y0+22,18,col,b4,MONO)
            c.set_source_rgba(*CY,b4);c.set_line_width(3.5)
            m=max(2,int(n*prog))
            for k in range(m):
                xx=x0+k/(n-1)*cw;yy=y0+ch-(pts[k]-lo)/(hi-lo)*ch
                (c.move_to if k==0 else c.line_to)(xx,yy)
            c.stroke()
            txt(c,'WTI CRUDE · 5-MIN',x0,y0+ch+30,18,WHITE,0.7*b4,MONO,False)
            txt(c,f'${pts[m-1]:.2f}',x0+cw,y0+ch+30,22,CY,b4,MONO,True,'r')
        b5=ss(20.0,20.4,t)
        txt(c,f'{NT} tanks  ·  41 seconds',W/2,H-78,30,WHITE,0.85*b5,MONO,False,'c')
        txt(c,'Imagery: USDA NAIP · contains modified Copernicus Sentinel data',W/2,H-32,16,WHITE,0.45*b5,MONO,False,'c')
    surf.flush()
    o=np.ndarray((H,W,4),np.uint8,surf.get_data())
    a=o[...,3:4].astype(np.uint16)
    return (bg.astype(np.uint16)*(255-a)//255+o[...,:3]).astype(np.uint8)
# hero shadow measurement (real pixels)
def measure():
    x,y,r=HERO['x'],HERO['y'],HERO['r'];R=int(r);xi,yi=int(x),int(y)
    row=cv2.cvtColor(cv2.medianBlur(naip[yi-5:yi+6,xi-R:xi+R],5),cv2.COLOR_BGR2HSV)[5,:,2]
    w=np.argmax(row>210) # first bright from west edge
    return float(w)
SHL=measure()
DROP=(1-HERO['fill'])*14.6
EL=math.degrees(math.atan(DROP/(SHL*0.6)))
EIA=24.2
rng=np.random.default_rng(7)
p=[71.40];
for i in range(1,140):
    drift=0.0
    if i>=int(140*0.80): drift=0.055 if i<int(140*0.80)+8 else 0.004
    p.append(p[-1]+rng.normal(0,0.035)+drift)
CHART=[v+(81.25-p[-1]) for v in p]
HERO_MASK=None
def frame(t):
    cam=camera(t)
    bg=base(*cam)
    # hero shadow tint
    if 9.2<t<12.2:
        a=ss(9.2,9.7,t)*(1-ss(11.7,12.2,t))
        x,y,r=HERO['x'],HERO['y'],HERO['r'];R=int(r*1.02)+1;xi,yi=int(x),int(y)
        crop=naip[yi-R:yi+R+1,xi-R:xi+R+1]
        hsv=cv2.cvtColor(cv2.medianBlur(crop,5),cv2.COLOR_BGR2HSV)
        d=np.hypot(*np.mgrid[-R:R+1,-R:R+1]);msk=((d<r*0.97)&(hsv[...,2]<205)).astype(np.float32)
        cx,cy,ww=cam;k=W/ww
        M=np.float32([[k,0,(xi-R-cx+ww/2)*k],[0,k,(yi-R-cy+ww*H/W/2)*k]])
        mo=cv2.warpAffine(msk,M,(W,H),flags=cv2.INTER_LINEAR)[...,None]*0.5*a
        tint=np.array([40,120,255],np.float32)
        bg=(bg.astype(np.float32)*(1-mo)+tint*mo).astype(np.uint8)
    if t>=16.4:
        a=ss(16.4,17.0,t)
        sm=cv2.GaussianBlur(cv2.resize(bg,(W//4,H//4),interpolation=cv2.INTER_AREA),(0,0),3)
        bl=cv2.resize(sm,(W,H),interpolation=cv2.INTER_LINEAR)
        dark=(bl.astype(np.float32)*0.32).astype(np.uint8)
        bg=cv2.addWeighted(bg,1-a,dark,a,0)
    return overlay(t,cam,bg)
if __name__=='__main__':
    if sys.argv[1]=='stills':
        for t in map(float,sys.argv[2:]):
            cv2.imwrite(f'/tmp/st_{t:05.2f}.jpg',frame(t))
    else:
        i0,i1=int(sys.argv[2]),int(sys.argv[3])
        import subprocess
        p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-preset','veryfast','-crf','17','-pix_fmt','yuv420p',sys.argv[4]],stdin=subprocess.PIPE)
        for i in range(i0,i1): p.stdin.write(frame(i/FPS).tobytes())
        p.stdin.close();p.wait()
