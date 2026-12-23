"""summary.py <results>: falls and medians of a policy under the reference ones (references.txt), and the verdict."""
import collections,os,re,statistics as st,sys
def read(p):
  F=collections.defaultdict(lambda:[0,0]); M=collections.defaultdict(lambda:collections.defaultdict(list))
  for l in open(p):
    m=re.match(r"(WALK|REAL) (\w+?)_(ref|direct|speed)_d(\d+)_k(\d+)(\+push)?",l)
    if not m or "no log" in l: continue
    k=m[2]+" "+m[3]
    if m[1]=="WALK": F[k][1]+=1; F[k][0]+="fall none" not in l
    for n,w,r in (("legvib","WALK",r"legvib 4-12Hz swing ([\d.]+)"),("vx","WALK",r"x\+0.15:([\d.]+)"),("roll","WALK",r"torso walk roll ([\d.]+)"),("lift","WALK",r"lift med ([\d.]+)"),("contact","REAL",r"contact speed med ([\d.]+)"),("peakBW","REAL",r"peak med ([\d.]+)"),("rest","REAL",r"rest 2-10Hz enc +([\d.]+)")):
      x=re.search(r,l)
      if x and w==m[1] and not m[6]: M[k][n].append(float(x[1]))
  return F,M
C=("legvib","rest","vx","roll","contact","peakBW","lift"); here=os.path.dirname(os.path.abspath(__file__))
print(f"{'policy':24s} falls  "+" ".join(f"{n:>8s}" for n in C))
for p in (here+"/references.txt",sys.argv[1]):
  F,M=read(p)
  for k,(a,b) in F.items(): print(f"{k:24s} {a}/{b}   "+" ".join(f"{st.median(M[k][n]):8.2f}" if M[k][n] else "       -" for n in C))
a,b=next(iter(F.values()),(0,0))
print("VERDICT:","INCOMPLETE, %d walks of 9"%b if b!=9 else "FAILS, %d falls of 9"%a if a>1 else "HOLDS, %d falls of 9: compare the vibration and the landings with the references"%a)
