
"""Game/search implementations for Lab 05."""
import numpy as np, random, time

def c4_actions(b): return [c for c in range(b.shape[1]) if b[0,c]==0]
def c4_result(b,p,a):
 x=b.copy()
 for r in range(x.shape[0]-1,-1,-1):
  if x[r,a]==0: x[r,a]=p; break
 return x
def c4_winner(b,k=4):
 R,C=b.shape
 for r in range(R):
  for c in range(C):
   p=b[r,c]
   if p and any(all(0<=r+i*dr<R and 0<=c+i*dc<C and b[r+i*dr,c+i*dc]==p for i in range(k)) for dr,dc in ((0,1),(1,0),(1,1),(1,-1))): return int(p)
 return 0
def c4_terminal(b,k=4): return bool(c4_winner(b,k) or not c4_actions(b))
def c4_utility(b,k=4): return float(c4_winner(b,k))
def c4_heuristic(b,p,k=4):
 w=c4_winner(b,k)
 if w:return 1e6*w*p
 R,C=b.shape; score=0.
 for r in range(R):
  for c in range(C):
   for dr,dc in ((0,1),(1,0),(1,1),(1,-1)):
    cells=[(r+i*dr,c+i*dc) for i in range(k)]
    if all(0<=rr<R and 0<=cc<C for rr,cc in cells):
     v=[b[rr,cc] for rr,cc in cells]; own=v.count(p); opp=v.count(-p)
     weights=(0,1,8,60,10000)
     if not opp:score+=weights[own]
     if not own:score-=weights[opp]
 return score
def c4_search(b,p=1,depth=None,k=4,ordered=True):
 nodes=0
 def rec(s,pl,d,al,be):
  nonlocal nodes
  nodes+=1; w=c4_winner(s,k)
  if w:return 1e6*w*p
  acts=c4_actions(s)
  if not acts:return 0.
  if d==0:return c4_heuristic(s,p,k)
  if ordered:acts.sort(key=lambda c:abs(c-(s.shape[1]-1)/2))
  mx=pl==p; best=-float('inf') if mx else float('inf')
  for a in acts:
   v=rec(c4_result(s,pl,a),-pl,None if d is None else d-1,al,be)
   if mx:best=max(best,v);al=max(al,best)
   else:best=min(best,v);be=min(be,best)
   if be<=al:break
  return best
 acts=c4_actions(b)
 if ordered:acts.sort(key=lambda c:abs(c-(b.shape[1]-1)/2))
 best=-float('inf'); move=None
 for a in acts:
  v=rec(c4_result(b,p,a),-p,None if depth is None else depth-1,-float('inf'),float('inf'))
  if v>best:best,move=v,a
 return move,best,nodes
def c4_random(b,player=1):return random.choice(c4_actions(b))
def c4_pmcs(b,p=1,N=100,k=4):
 acts=c4_actions(b); scores={a:0 for a in acts}
 for a in acts:
  for _ in range(N):
   x=c4_result(b,p,a); pl=-p
   while not c4_terminal(x,k):
    x=c4_result(x,pl,random.choice(c4_actions(x)));pl=-pl
   scores[a]+=c4_winner(x,k)*p
 return max(acts,key=lambda a:scores[a]) if acts else None
def c4_play(a1,a2,shape=(4,4),games=100,k=4):
 out={1:0,-1:0,0:0}; elapsed=0.; moves=0
 for _ in range(games):
  b=np.zeros(shape,dtype=int);p=1
  while not c4_terminal(b,k):
   t=time.perf_counter();a=(a1 if p==1 else a2)(b.copy(),p);elapsed+=time.perf_counter()-t;moves+=1
   if a not in c4_actions(b):raise ValueError("Illegal action")
   b=c4_result(b,p,a)
   if c4_winner(b,k):break
   p=-p
  out[c4_winner(b,k)]+=1
 return {"X_wins":out[1],"O_wins":out[-1],"draws":out[0],"games":games,"avg_seconds_per_move":elapsed/max(moves,1)}
def mean_actions(b,p):
 R,C=b.shape; acts=[("drop",c) for c in c4_actions(b)]
 for src in range(C):
  if b[-1,src]==-p:
   acts.extend(("mean",src,dst) for dst in range(C))
 return acts
def mean_terminal(b,p=1): return bool(c4_winner(b,4) or not mean_actions(b,p))
def mean_result(b,p,a):
 if a[0]=="drop":return c4_result(b,p,a[1])
 _,src,dst=a;x=b.copy();disc=x[-1,src];x[-1,src]=0;col=x[:,src];vals=col[col!=0];x[:,src]=0
 if len(vals):x[-len(vals):,src]=vals
 for r in range(x.shape[0]-1,-1,-1):
  if x[r,dst]==0:x[r,dst]=disc;break
 return x
def mean_search(b,p=1,depth=4):
 nodes=0
 def rec(s,pl,d,al,be):
  nonlocal nodes
  nodes+=1;w=c4_winner(s)
  if w:return 1e6*w*p
  acts=mean_actions(s,pl)
  if not acts:return 0.
  if d==0:return c4_heuristic(s,p)
  mx=pl==p;best=-float('inf') if mx else float('inf')
  for act in acts:
   v=rec(mean_result(s,pl,act),-pl,d-1,al,be)
   if mx:best=max(best,v);al=max(al,best)
   else:best=min(best,v);be=min(be,best)
   if be<=al:break
  return best
 acts=mean_actions(b,p);best=-float('inf');move=None
 for act in acts:
  v=rec(mean_result(b,p,act),-p,depth-1,-float('inf'),float('inf'))
  if v>best:best,move=v,act
 return move,best,nodes
def db_empty(size=(3,3)):return {"size":tuple(size),"lines":{},"boxes":{}}
def db_actions(s):
 R,C=s["size"]
 return [("h",r,c) for r in range(R) for c in range(C-1) if ("h",r,c) not in s["lines"]]+[("v",r,c) for r in range(R-1) for c in range(C) if ("v",r,c) not in s["lines"]]
def _db_edges(r,c):return [("h",r,c),("h",r+1,c),("v",r,c),("v",r,c+1)]
def db_result(s,p,a):
 x={"size":s["size"],"lines":dict(s["lines"]),"boxes":dict(s["boxes"])};x["lines"][tuple(a)]=True;R,C=x["size"]
 for r in range(R-1):
  for c in range(C-1):
   if (r,c) not in x["boxes"] and all(e in x["lines"] for e in _db_edges(r,c)):x["boxes"][(r,c)]=p
 return x
def db_score(s,p):return sum(v==p for v in s["boxes"].values())-sum(v==-p for v in s["boxes"].values())
def db_terminal(s):return not db_actions(s)
def db_next(s,p,a):
 x=db_result(s,p,a);return p if len(x["boxes"])>len(s["boxes"]) else -p
def db_search(s,p=1,depth=4):
 nodes=0
 def rec(st,pl,d,al,be):
  nonlocal nodes
  nodes+=1
  if db_terminal(st):return db_score(st,p)*100
  if d==0:return db_score(st,p)*10
  acts=db_actions(st);mx=pl==p;best=-float('inf') if mx else float('inf')
  for act in acts:
   ns=db_result(st,pl,act);npl=pl if len(ns["boxes"])>len(st["boxes"]) else -pl
   v=rec(ns,npl,d-1,al,be)
   if mx:best=max(best,v);al=max(al,best)
   else:best=min(best,v);be=min(be,best)
   if be<=al:break
  return best
 acts=db_actions(s);best=-float('inf');move=None
 for act in acts:
  ns=db_result(s,p,act);pl=p if len(ns["boxes"])>len(s["boxes"]) else -p
  v=rec(ns,pl,depth-1,-float('inf'),float('inf'))
  if v>best:best,move=v,act
 return move,best,nodes
def db_random(s,player=1):return random.choice(db_actions(s))
