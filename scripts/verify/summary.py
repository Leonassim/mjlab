"""summary.py <results>: falls and medians of a policy under the reference ones (references.txt), and the verdict."""
import collections,os,re,statistics as st,sys
def read(p):
  F=collections.defaultdict(lambda:[0,0]); M=collections.defaultdict(lambda:collections.defaultdict(list))
  for l in open(p):
    m=re.match(r"(WALK|REAL|SYM) (\w+?)_(ref|direct|speed)_d(\d+)_k(\d+)(\+push)?",l)
    if not m or "no log" in l: continue
    k=m[2]+" "+m[3]
    if m[1]=="WALK": F[k][1]+=1; F[k][0]+="fall none" not in l
    for n,w,r in (("uneven","SYM",r"differ by ([\d.]+)"),("legvib","WALK",r"legvib 4-12Hz swing ([\d.]+)"),("vx","WALK",r"x\+0.15:([\d.]+)"),("roll","WALK",r"torso walk roll ([\d.]+)"),("lift","WALK",r"lift med ([\d.]+)"),("tilt","WALK",r"flat roll p95 ([\d.]+)"),("left","WALK",r"y\+0.12:(-?[\d.]+)"),("right","WALK",r"y-0.12:(-?[\d.]+)"),("contact","REAL",r"contact speed med ([\d.]+)"),("peakBW","REAL",r"peak med ([\d.]+)"),("rest","REAL",r"rest 2-10Hz enc +([\d.]+)")):
      x=re.search(r,l)
      if x and w==m[1] and not m[6]: M[k][n].append(float(x[1]))
  return F,M
C=("legvib","rest","vx","roll","contact","peakBW","lift","tilt","left","right","uneven"); here=os.path.dirname(os.path.abspath(__file__))
print(f"{'policy':24s} falls  "+" ".join(f"{n:>8s}" for n in C))
for p in (here+"/references.txt",sys.argv[1]):
  F,M=read(p)
  for k,(a,b) in F.items(): print(f"{k:24s} {a}/{b}   "+" ".join(f"{st.median(M[k][n]):8.2f}" if M[k][n] else "       -" for n in C))
a,b=next(iter(F.values()),(0,0))
print("VERDICT:","INCOMPLETE, %d walks of 9"%b if b!=9 else "FAILS, %d falls of 9"%a if a>1 else "HOLDS, %d falls of 9: compare the vibration and the landings with the references"%a)
# gait of the walk on the robot: lift 7 cm, 0.7 of the speed asked at 0.15 m/s forward and 0.54 to the left, 0.29 to the right. Roll of the stance foot: the sole gives under the pressure point, 0.45 deg per cm
# in simulation, 0.3 to 0.45 on the robot; the walks done on the robot on 2026-12-28 show 3.2 to 3.9 deg on this measure, so the limit is 4.0 (3.0 came from the contact model used before 2026-12-29).
L=(("lift",6.5,1,"cm of lift"),("tilt",4.0,-1,"deg of roll of the stance foot"),("vx",0.65,1,"of the forward speed"),("left",0.3,1,"of the speed to the left"),("right",0.25,1,"of the speed to the right"),("uneven",1.5,-1,"cm between the left and the right step"))
for k in F:
  bad=[f"{st.median(M[k][n]):.2f} {t} ({'at least' if s>0 else 'at most'} {v})" for n,v,s,t in L if M[k][n] and s*st.median(M[k][n])<s*v]
  print(f"GAIT {k}:", "clean" if not bad else "NOT CLEAN: "+", ".join(bad))
