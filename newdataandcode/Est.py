from rdkit import Chem
from rdkit.Chem import AllChem ,rdMolDescriptors,Draw
import pandas as pd
import numpy as np
import math
#import libset
import lib_no_c as libset
import pickle
from pathlib import Path
from io import StringIO
import sys 

from mpi4py import MPI
comm = MPI.COMM_WORLD
size = comm.Get_size()
rank = comm.Get_rank()
#rank = comm.rank

ndecimal=0 

sllist=[0.02,0.08,0.15,0.3,0.7,0.85]
nsc=500
dset='Est'
dat=pd.read_csv(dset+".csv")
label='Est'
smi='SMILES'
#y=dat.char
y=dat[label]
alls=dat[smi]

##
nsmiles=int(np.ceil(len(alls)/size))

i=rank
start=i*nsmiles
end=min((i+1)*nsmiles,len(alls))

#start=(int(sys.argv[1])-1)*100+25
#end=int(sys.argv[1])*100

mysmilse=alls[start:end]
#print("rank",rank,len(mysmilse))


mx=pd.DataFrame()
if len(mysmilse)<=500:
    xtmp=libset.mym3dn(mysmilse,sllist,nsc,i)
    mx=pd.concat((mx,xtmp),ignore_index=True)
else:
    for i in range(math.floor(len(mysmilse)/500)):
        print("processing:",i*500)
        xtmp=libset.mym3dn(mysmilse[i*500:(i+1)*500],sllist,nsc,i)
        #x=pd.concat((x,xtmp),axis=1)
        mx=pd.concat((mx,xtmp),ignore_index=True)
        print((i+1)*500, "is good")
    xtmp=libset.mym3dn(mysmilse[(i+1)*500:len(mysmilse)],sllist,nsc,i)
    mx=pd.concat((mx,xtmp),ignore_index=True)

#print("mx done",rank,mx)

all_x = comm.gather(mx, root=0)

if rank == 0:
    # Combine the gathered DataFrames into a single DataFrame
    x = pd.concat(all_x, ignore_index=True)
    print(x)
    for sl in sllist:
        print('Start Descriptor sl=',sl)
        name='s'+str(int(sl*100))
        nfile=dset+smi+'sl'+str(sl)+".pkl"
        nx=x[name]
        nx=np.array(nx)
        nx=nx.reshape((len(alls),-1))
        #nx=nx.reshape((100,-1))
        ny=np.array(y)
        n=np.column_stack((nx,ny))
        #print(pd.DataFrame(n))
        with open(nfile,'wb') as f:
            pickle.dump(n, f)

