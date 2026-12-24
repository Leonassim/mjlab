#!/usr/bin/env bash
# dtall.sh: does a 5 ms physics step change the verdict on a policy? Old and new policies, posture task and direct mode, on the corrected plant with the
# robot's hips: 2 x 93 robots, 20 s of flat walking (climber: step edges, 33 s), 2.5 ms against 5 ms with the same seeds. CPU, five at a time.
cd ~/mjlab-rhps1; D=logs/physdt/all; mkdir -p $D; L=scripts/stairs
one() { ck=$1; ge=$2; dt=$3; seed=$4; case $dt in 2.5) T="RHPS1_PHYS_DT=0.0025 RHPS1_DECIMATION=8";; 5) T="RHPS1_PHYS_DT=0.005 RHPS1_DECIMATION=4";; esac
  F="LEVEL=0 SMOKE_T=20 RHPS1_STAIRS_OBST_H=0.001,0.001 RHPS1_STAIRS_OBST_TILT_P=0 RHPS1_STAIRS_SAT_T0=0 RHPS1_STAIRS_OBST_SLOPE=0.02"; [ $ck = od ] && { F="FAM=pyr LEVEL=3 SMOKE_T=33"; export DS_IT=47006; }
  P="RHPS1_DRIVE_ROT=KNEE RHPS1_DRIVE_ROTOR=1 RHPS1_LINK_ARMATURE=0.03 RHPS1_SERIES_K_KNEE=7000,10300 RHPS1_SERIES_DAMP_KNEE=0.01,0.04 RHPS1_SERIES_K_CROTCH_P=5800,8500 RHPS1_SERIES_K_CROTCH_R=5800,8500 RHPS1_SERIES_DAMP_CROTCH_P=0.05,0.10 RHPS1_SERIES_DAMP_CROTCH_R=0.05,0.10"
  s=$(date +%s); GATE_ENV=$L/$ge.env THREADS=3 bash $L/probe.sh fielddiag.py pdloc $ck.pt $ck-$dt-$seed -- SMOKE_N=96 SEED=$seed RHPS1_STAIRS_SCAN_FIELD=0 RHPS1_STAIRS_SCAN_DX=0 $F $P $T > $D/$ck-$dt-$seed.txt 2>&1; echo "WALL $(($(date +%s)-s))" >> $D/$ck-$dt-$seed.txt; }
export -f one; export D L
for s in 3 4; do for c in "n pn1" "pna pn1" "bb pn1" "h pn1" "pda pn2" "pnb pn2" "od ob4"; do for dt in 2.5 5; do echo "$c $dt $s"; done; done; done | xargs -P5 -L1 bash -c 'one "$@"' _
python3 - <<'P'
import re,glob
N=dict(n='cz0g 3500, task',pna='pn1 3500, task',bb='cz6 21500, task',h='wkvmr 117500, task',pda='pd1 3500, direct',pnb='pn2 3500, direct',od='climber 74000, task'); T={}
for k,n in N.items():
  o=[]
  for dt in ('2.5','5'):
    f=t=w=r=0
    for s in '34':
      x=open(f'logs/physdt/all/{k}-{dt}-{s}.txt').read(); m=re.search(r"robots (\d+) ends \{(.*?)\}",x)
      if not m: print(k,dt,s,'NO RESULT',x[-200:]); continue
      e=re.search(r"fell': (\d+)",m[2]); r+=int(m[1]); f+=int(e[1]) if e else 0; t+=float(re.search(r"tilted ([\d.]+)%",x)[1])/2; w+=int(re.search(r"WALL (\d+)",x)[1])/2
    o.append((f,r,t,w)); T[dt]=T.get(dt,0)+f
  print(f"{n:22s} falls {o[0][0]:3d} -> {o[1][0]:3d} of {o[0][1]} | soles tilted {o[0][2]:.1f} -> {o[1][2]:.1f} % | wall {o[0][3]:.0f} -> {o[1][3]:.0f} s")
print('total falls',T)
P
