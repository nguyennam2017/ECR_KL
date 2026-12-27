"""Independent literal state machine for validation (not the experiment engine).

A Numba-compiled replay receives only a truth-table oracle and selected rewards,
never means or random-generator state. No C++ policy/numeric code is imported.
The table is accessed solely through the counted oracle primitive.
"""
import math
import numpy as np
from numba import njit

@njit(cache=True)
def _query(mask,truth):
    return truth[mask]

@njit(cache=True)
def _index(sum_,count,t,iterations):
    if count==0 or sum_==count:return 1.0
    p=sum_/count
    target=(math.log(t+1)+6*math.log(1+math.log(t+1)))/count
    low,high=p,1.0
    for k in range(iterations):
        mid=(low+high)/2
        if mid==1.0:value=math.inf
        elif p==0.0:value=-math.log1p(-mid)
        else:value=p*math.log(p/mid)+(1-p)*math.log((1-p)/(1-mid))
        if value<=target:low=mid
        else:high=mid
    return high

@njit(cache=True)
def _descending(values):
    order=np.arange(len(values))
    for k in range(1,len(order)):
        i=order[k];j=k
        while j>0 and values[i]>values[order[j-1]]:
            order[j]=order[j-1];j-=1
        order[j]=i
    return order

@njit(cache=True)
def _build(order,rank,truth):
    d=len(order);q=0;B=np.empty(rank,np.int64);nb=0;mask=0
    for i in order:
        q+=1
        if _query(mask | (1<<i),truth):
            B[nb]=i;nb+=1;mask|=1<<i
            if nb==rank:break
    outside=np.empty(d-rank,np.int64);partners=np.full(d,-1,np.int64)
    prefix=np.zeros(rank+1,np.int64)
    for k in range(rank):prefix[k+1]=prefix[k] | (1<<B[k])
    j=0
    for i in range(d):
        if not mask & (1<<i):
            outside[j]=i;j+=1
            low,high=1,rank
            while low<high:
                middle=(low+high)//2;q+=1
                if _query(prefix[middle] | (1<<i),truth):low=middle+1
                else:high=middle
            partners[i]=B[low-1]
    actions=np.empty(d-rank+1,np.int64);actions[0]=mask
    for k in range(d-rank):actions[k+1]=(mask ^ (1<<partners[outside[k]])) | (1<<outside[k])
    return B,mask,outside,partners,actions,q

@njit(cache=True)
def replay(actions_rewards,truth,d,rank,full=True,iterations=48):
    """Decide before consuming each supplied reward; audit against supplied action."""
    N=np.zeros(d,np.int64);S=N.copy();n=N.copy();s=N.copy();z=N.copy()
    order=np.arange(d);queries=0;builds=0;completed=0
    B,base,outside,partners,cover,cost=_build(order,rank,truth)
    if full:queries+=cost;builds=1
    phase=0;position=0;age=0;ell=0;cycles=0
    ev=np.zeros((10000,4),np.int64);ne=0;last=0
    for step in range(len(actions_rewards)):
        t=step+1
        if full:
            if phase!=1:a=cover[position]
            elif ell%2==0:a=base
            else:
                U=np.empty(d)
                for i in range(d):U[i]=_index(S[i],N[i],t,iterations)
                a=base;maxgain=0.
                for i in outside:
                    gain=U[i]-U[partners[i]]
                    if gain>maxgain:maxgain=gain;a=(base ^ (1<<partners[i])) | (1<<i)
        else:
            U=np.empty(d)
            for i in range(d):U[i]=_index(S[i],N[i],t,iterations)
            order=_descending(U);a=0;nb=0
            for i in order:
                queries+=1
                if _query(a | (1<<i),truth):a|=1<<i;nb+=1
                if nb==rank:break
        if a!=int(actions_rewards[step,0]):return t,N,S,n,s,queries,builds,completed,last,ev[:ne]
        reward=int(actions_rewards[step,1])
        for i in range(d):
            if a & (1<<i):N[i]+=1;S[i]+=int(bool(reward & (1<<i)))
        if not full:continue
        if phase==2:
            if position==0:
                for i in B:z[i]+=int(bool(reward & (1<<i)))
            else:
                i=outside[position-1];z[i]+=int(bool(reward & (1<<i)))
            position+=1
            if position==len(cover):
                position=0;cycles+=1
                order2=_descending(z)
                width=2*math.sqrt((math.log(32*d)+2*math.log(cycles))/(2*cycles))
                stop=True
                for k in range(1,d):
                    if (z[order2[k-1]]-z[order2[k]])/cycles<=width:stop=False
                if stop:
                    order=order2;completed+=1;last=t
                    ev[ne]=np.array([2,t,cycles,queries]);ne+=1
                    B,base,outside,partners,cover,cost=_build(order,rank,truth)
                    queries+=cost;builds+=1;n[:]=0;s[:]=0;age=0;ell=0;position=0;phase=0
                    ev[ne]=np.array([3,t,cycles,queries]);ne+=1
            continue
        for i in range(d):
            if a & (1<<i):n[i]+=1;s[i]+=int(bool(reward & (1<<i)))
        age+=1
        if phase==0:
            position+=1
            if position<len(cover):continue
            phase=1;position=0
        else:ell+=1
        means=s/n;radius=np.sqrt((math.log(32*d)+6*math.log(age))/(2*n));found=False
        for k in range(rank-1):
            left,right=B[k+1],B[k]
            if means[left]-means[right]>2*(radius[left]+radius[right]):found=True;break
        if not found:
            for left in outside:
                right=partners[left]
                if means[left]-means[right]>2*(radius[left]+radius[right]):found=True;break
        if found:
            phase=2;position=0;cycles=0;z[:]=0
            ev[ne]=np.array([1,t,cycles,queries]);ne+=1
    return 0,N,S,n,s,queries,builds,completed,last,ev[:ne]
