"""Общие функции практикума. Вход модели — только пиксели, без метаданных."""
from pathlib import Path
import copy,json,time
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
ROOT=Path(__file__).resolve().parent

def setup(seed=7):
    np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)

def load_split(name):
    with np.load(ROOT/'data'/f'{name}.npz',allow_pickle=False) as d:return {k:d[k] for k in d.files}

def tensor(x):return torch.from_numpy(x.astype(np.float32)/255.)

class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(nn.Conv2d(1,8,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
          nn.Conv2d(8,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
          nn.Conv2d(16,24,3,padding=1),nn.ReLU())
        self.pool=nn.AdaptiveMaxPool2d(1)
        self.head=nn.Linear(24,2)
    def forward(self,x):return self.head(self.pool(self.features(x)).flatten(1))

@torch.no_grad()
def predict(model,x,batch=128):
    model.eval();out=[]
    for i in range(0,len(x),batch):out.append(model(tensor(x[i:i+batch])).softmax(1).numpy())
    return np.concatenate(out)

def score(model,x,y):
    p=predict(model,x);pred=p.argmax(1)
    return {'accuracy':float((pred==y).mean()),
            'recall_defect':float((pred[y==1]==1).mean()),
            'false_alarm':float((pred[y==0]==1).mean()),
            'ce':float(-np.log(np.clip(p[np.arange(len(y)),y],1e-8,1)).mean())}

def fit(mode,epochs=30,seed=7):
    """Одинаковые семейства, число примеров и порядок. Меняется только фон train."""
    setup(seed);train=load_split('train');val=load_split('val')
    if mode=='biased':x=np.concatenate([train['biased'],train['biased']])
    elif mode=='balanced':x=np.concatenate([train['dark'],train['light']])
    else:raise ValueError(mode)
    y=np.tile(train['y'],2)
    gen=torch.Generator().manual_seed(seed)
    loader=DataLoader(TensorDataset(tensor(x),torch.from_numpy(y)),batch_size=64,shuffle=True,generator=gen)
    model=TinyCNN();opt=torch.optim.Adam(model.parameters(),lr=.003)
    # Обе модели используют один validation-протокол, без доступа к dev/test.
    vx=np.concatenate([val['dark'],val['light']]);vy=np.tile(val['y'],2)
    best=float('inf');best_state=None;history=[];start=time.perf_counter()
    for epoch in range(1,epochs+1):
        model.train();total=0;n=0
        for xb,yb in loader:
            opt.zero_grad(set_to_none=True);logits=model(xb)
            loss=nn.functional.cross_entropy(logits,yb);loss.backward();opt.step()
            total+=loss.item()*len(yb);n+=len(yb)
        met=score(model,vx,vy)
        history.append({'epoch':epoch,'train_ce':total/n,'val_ce':met['ce'],'val_accuracy':met['accuracy']})
        if met['ce']<best:best=met['ce'];best_state=copy.deepcopy(model.state_dict());best_epoch=epoch
    model.load_state_dict(best_state);model.eval()
    info={'mode':mode,'seed':seed,'epochs':epochs,'best_epoch':best_epoch,
          'seconds':time.perf_counter()-start,'train_samples_per_epoch':len(y),
          'parameters':sum(p.numel() for p in model.parameters()),'torch':torch.__version__}
    return model,history,info

def save_model(model,name):
    (ROOT/'checkpoints').mkdir(exist_ok=True)
    torch.save(model.state_dict(),ROOT/'checkpoints'/f'{name}.pt')

def load_model(name):
    m=TinyCNN();m.load_state_dict(torch.load(ROOT/'checkpoints'/f'{name}.pt',map_location='cpu',weights_only=True));m.eval();return m

def paired_effect(model,d):
    a=predict(model,d['dark'])[:,1];b=predict(model,d['light'])[:,1]
    return {'flip_rate':float(((a>=.5)!=(b>=.5)).mean()),
            'mean_abs_probability_change':float(np.abs(a-b).mean())}

def receptive_fields():
    # r — размер RF, j — шаг центров относительно исходного изображения.
    r,j=1,1;result=[]
    for name,k,s in [('conv1',3,1),('pool1',2,2),('conv2',3,1),('pool2',2,2),('conv3',3,1)]:
        r=r+(k-1)*j;j=j*s;result.append((name,r,j))
    return result
