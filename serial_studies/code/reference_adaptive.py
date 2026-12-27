"""Independent procedural replay of the V148 policies (Numba, set-free arrays).

The replay consumes a counted truth-table oracle and the selected observations.
It never receives the instance means, optimal basis, or the C++ policy state.
The published MAUB rules use realized leader visits; initialization conventions
are specified in provenance/baseline_protocol.md.
"""
import math
import numpy as np
from numba import njit
from reference_learner import _build, _descending

@njit(cache=True)
def index_f(s,n,f,it):
    if n==0 or s==n:return 1.
    p=s/n;lo=p;hi=1.
    for _ in range(it):
        mid=(lo+hi)/2
        if mid>=1.:v=math.inf
        elif p==0:v=-math.log1p(-mid)
        else:v=p*math.log(p/mid)+(1-p)*math.log((1-p)/(1-mid))
        if v<=f/n:lo=mid
        else:hi=mid
    return hi

@njit(cache=True)
def greedy_ref(order,r,truth):
    mask=0;queries=0;nb=0;B=np.zeros(r,np.int64)
    for i in order:
        queries+=1
        if truth[mask|(1<<i)]:mask|=1<<i;B[nb]=i;nb+=1
        if nb==r:break
    return mask,B,queries

@njit(cache=True)
def ascending_basis(B,means):
    # Selection sort uses the element ID to break ties, not prior basis order.
    out=B.copy()
    for k in range(len(out)):
        best=k
        for j in range(k+1,len(out)):
            if means[out[j]]<means[out[best]] or (means[out[j]]==means[out[best]] and out[j]<out[best]):best=j
        a=out[k];out[k]=out[best];out[best]=a
    return out

@njit(cache=True)
def neighbors_ref(base,B,d,means,truth):
    order=ascending_basis(B,means);partner=np.full(d,-1,np.int64);outside=np.empty(d-len(B),np.int64);q=0;k=0
    for i in range(d):
        if not base&(1<<i):outside[k]=i;k+=1
    for j in order:
        for i in outside:
            if partner[i]<0:
                q+=1
                if truth[(base^(1<<j))|(1<<i)]:partner[i]=j
    return order,partner,outside,q

@njit(cache=True)
def interval_partition(sigma,blocks,x,width,a,b):
    d=len(sigma);parents=blocks.copy()
    if parents[a]!=parents[b]:parents[:]=0
    # Independent O(d^3) component construction rather than a sorted sweep.
    root=np.arange(d)
    for i in range(d):
        for j in range(i):
            if parents[i]==parents[j] and abs(x[i]-x[j])<=width[i]+width[j]:
                ri=i;rj=j
                while root[ri]!=ri:ri=root[ri]
                while root[rj]!=rj:rj=root[rj]
                root[ri]=rj
    for i in range(d):
        ri=i
        while root[ri]!=ri:ri=root[ri]
        root[i]=ri
    oldrank=np.empty(d,np.int64)
    for k in range(d):oldrank[sigma[k]]=k
    centers=np.zeros(d)
    for i in range(d):
        if root[i]==i:
            total=0.;n=0
            for j in range(d):
                if root[j]==i:total+=x[j];n+=1
            centers[i]=total/n
    # Distinct components have disjoint hulls, so centers order their hulls.
    order=sigma.copy()
    for k in range(d):
        best=k
        for j in range(k+1,d):
            ii=order[j];jj=order[best]
            before=parents[ii]<parents[jj]
            if parents[ii]==parents[jj]:
                if root[ii]!=root[jj]:before=centers[root[ii]]>centers[root[jj]]
                else:before=oldrank[ii]<oldrank[jj]
            if before:best=j
        v=order[k];order[k]=order[best];order[best]=v
    newblock=np.empty(d,np.int64);bno=0
    for k in range(d):
        if k and root[order[k]]!=root[order[k-1]]:bno+=1
        newblock[order[k]]=bno
    return order,newblock,newblock[a]!=newblock[b]

@njit(cache=True)
def replay_revision(trace,truth,d,r,policy,h0=0,K=0,iterations=48):
    # policy: ecr=0,target=1,warm=2,warm_target=3,boot=4,boot_target=5,klosm=6,maub=7,greedy=8
    targeted=policy==1 or policy==3 or policy==5;boot=policy==4 or policy==5
    N=np.zeros(d,np.int64);S=N.copy();n=N.copy();s=N.copy();bn=N.copy();bs=N.copy();need=N.copy()
    sigma=np.arange(d);blocks=np.zeros(d,np.int64);queries=0;builds=0;repairs=0;completed=0;fallbacks=0;accepted=0
    base=0;B=np.zeros(r,np.int64);outside=np.zeros(d-r,np.int64);partner=np.full(d,-1,np.int64);cover=np.zeros(d-r+1,np.int64)
    age=0;ell=0;pos=0;cycles=0;cap=0;wa=-1;wb=-1;w=0.;width=np.zeros(d);phase=2
    counts=np.zeros(d-r+1,np.int64);action_pos=0;remaining=0
    visits=np.zeros(1<<d,np.int64);stored=np.zeros(r,np.int64)
    if policy==6 or policy==8:phase=6
    elif policy==7:
        B,base,outside,partner,cover,c=_build(sigma,r,truth);queries+=c;builds+=1;phase=7
    elif h0>0:
        phase=0
        if boot:
            B,base,outside,partner,cover,c=_build(sigma,r,truth);queries+=c;builds+=1
    else:
        B,base,outside,partner,cover,c=_build(sigma,r,truth);queries+=c;builds+=1;phase=1
    for step in range(len(trace)):
        t=step+1;means=np.empty(d)
        for i in range(d):means[i]=S[i]/N[i] if N[i] else 0.
        if phase==0 and boot and t>1:
            start=False
            for k in range(1,K):
                if t-1==k*h0//K:start=True
            if start:
                sigma=_descending(means);B,base,outside,partner,cover,c=_build(sigma,r,truth);queries+=c;builds+=1;pos=0;ell=0
        if phase==6 and policy==7:
            higher=False
            for i in outside:
                if means[i]>means[partner[i]]:higher=True
            if higher:
                sigma=_descending(means);base,B,c=greedy_ref(sigma,r,truth);queries+=c
                stored,partner,outside,c=neighbors_ref(base,B,d,means,truth);queries+=c
            elif np.any(ascending_basis(B,means)!=stored):
                stored,partner,outside,c=neighbors_ref(base,B,d,means,truth);queries+=c
            visits[base]+=1;l=visits[base];a=base
            if (l-1)%(d-r+1)!=0:
                u=means+np.sqrt(2*math.log(l)/N);best=0.
                for i in outside:
                    gain=u[i]-u[partner[i]]
                    if gain>best:best=gain;a=(base^(1<<partner[i]))|(1<<i)
        elif phase==6 or (phase==0 and not boot):
            f=(0. if t<3 else math.log(t)+3*math.log(math.log(t))) if policy==6 else math.log(t+1)+6*math.log(1+math.log(t+1))
            u=np.empty(d)
            for i in range(d):u[i]=index_f(S[i],N[i],f,iterations)
            order=_descending(u);base,B,c=greedy_ref(order,r,truth);queries+=c;a=base
        elif phase==1 or phase==7 or phase==3 or phase==5 or (phase==0 and pos<len(cover)):a=cover[pos]
        elif phase==4:
            while remaining==0:
                action_pos+=1;remaining=counts[action_pos]
            a=cover[action_pos+1] if action_pos<len(outside) else cover[0]
        else:
            a=base
            if ell%2!=0:
                u=np.empty(d);f=math.log(t+1)+6*math.log(1+math.log(t+1))
                for i in range(d):u[i]=index_f(S[i],N[i],f,iterations)
                best=0.
                for i in outside:
                    gain=u[i]-u[partner[i]]
                    if gain>best:best=gain;a=(base^(1<<partner[i]))|(1<<i)
        if a!=int(trace[step,0]):return t,N,S,n,s,queries,builds,repairs,completed,fallbacks,accepted,phase,sigma,partner
        z=int(trace[step,1])
        for i in range(d):
            if a&(1<<i):N[i]+=1;S[i]+=int(bool(z&(1<<i)))
        if phase==6:continue
        if phase==0:
            if boot:
                if pos<len(cover):pos+=1
                else:ell+=1
            if t==h0:
                for i in range(d):means[i]=S[i]/N[i] if N[i] else 0.
                sigma=_descending(means);blocks[:]=0;B,base,outside,partner,cover,c=_build(sigma,r,truth);queries+=c;builds+=1;pos=0;ell=0;age=0;n[:]=0;s[:]=0;phase=1
            continue
        if phase==7:
            pos+=1
            if pos==len(cover):
                for i in range(d):means[i]=S[i]/N[i]
                sigma=_descending(means);base,B,c=greedy_ref(sigma,r,truth);queries+=c
                stored,partner,outside,c=neighbors_ref(base,B,d,means,truth);queries+=c;phase=6
            continue
        if phase==4 or phase==3 or phase==5:
            done=False
            if phase==4:
                for i in range(d):
                    if a&(1<<i) and bn[i]<need[i]:bn[i]+=1;bs[i]+=int(bool(z&(1<<i)))
                remaining-=1;done=np.all(bn>=need)
            else:
                if pos==0:
                    for i in B:bn[i]+=1;bs[i]+=int(bool(z&(1<<i)))
                else:
                    i=outside[pos-1];bn[i]+=1;bs[i]+=int(bool(z&(1<<i)))
                pos+=1
                if pos==len(cover):pos=0;cycles+=1;done=cycles==cap
            if done:
                x=bs/bn;order2,blocks2,separated=interval_partition(sigma,blocks,x,width,wa,wb)
                if phase==4 and not separated:
                    phase=5;fallbacks+=1;cycles=0;pos=0;bn[:]=0;bs[:]=0;width[:]=w
                else:
                    if phase==4:accepted+=1
                    sigma=order2;blocks=blocks2;completed+=1
                    B,base,outside,partner,cover,c=_build(sigma,r,truth);queries+=c;builds+=1;pos=0;ell=0;age=0;n[:]=0;s[:]=0;phase=1
            continue
        for i in range(d):
            if a&(1<<i):n[i]+=1;s[i]+=int(bool(z&(1<<i)))
        age+=1
        if phase==1:
            pos+=1
            if pos<len(cover):continue
            phase=2
        else:ell+=1
        local=s/n;radius=np.sqrt((math.log(32*d*d)+6*math.log(age))/(2*n));wa=-1;wb=-1
        for k in range(r-1):
            a1=B[k+1];b1=B[k]
            if local[a1]-local[b1]>2*(radius[a1]+radius[b1]):wa=a1;wb=b1;break
        if wa<0:
            for a1 in outside:
                b1=partner[a1]
                if local[a1]-local[b1]>2*(radius[a1]+radius[b1]):wa=a1;wb=b1;break
        if wa>=0:
            repairs+=1;g=(local[wa]-local[wb])/2;w=g/(4*d);cap=math.ceil(math.log((32 if targeted else 16)*d*d)/(2*w*w));bn[:]=0;bs[:]=0;cycles=0;pos=0;width[:]=w
            if not targeted:phase=3
            else:
                phase=4;ma=S[wa]/N[wa];mb=S[wb]/N[wb];lo=min(ma,mb);hi=max(ma,mb)
                for i in range(d):
                    dist=max(0.,lo-S[i]/N[i],S[i]/N[i]-hi);width[i]=max(w,dist/4);need[i]=math.ceil(math.log(32*d*d)/(2*width[i]*width[i]))
                counts[:]=0;incidental=np.zeros(d,np.int64)
                for k in range(len(outside)):
                    i=outside[k];counts[k]=need[i]
                    for j in B:
                        if j!=partner[i]:incidental[j]+=need[i]
                for j in B:counts[-1]=max(counts[-1],need[j]-incidental[j])
                action_pos=0;remaining=counts[0]
    return 0,N,S,n,s,queries,builds,repairs,completed,fallbacks,accepted,phase,sigma,partner
