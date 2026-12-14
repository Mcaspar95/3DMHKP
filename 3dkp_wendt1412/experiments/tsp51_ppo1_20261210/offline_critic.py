import math
import torch
from torch import nn
class Critic(nn.Module):
    def __init__(self,kind,stats):
        super().__init__()
        self.kind=kind
        self.lstm=nn.LSTM(18,64,batch_first=True)
        self.hidden=nn.Linear(64,64)
        self.head=nn.Linear(64,1)
        nn.init.orthogonal_(self.hidden.weight,math.sqrt(2));nn.init.zeros_(self.hidden.bias)
        nn.init.zeros_(self.head.weight);nn.init.constant_(self.head.bias,57. if kind=='raw_direct' else 0.)
        for key,value in stats.items():
            self.register_buffer(key,torch.as_tensor(value,dtype=torch.float32))

    def forward(self,x,best):
        if self.kind!='raw_direct':
            x=(x-self.x_mean)/self.x_sd
        hidden,_=self.lstm(x) # Full causal sequence; fresh zero state for each run.
        z=self.head(torch.tanh(self.hidden(hidden))).squeeze(-1)
        if self.kind=='raw_direct':
            return z*10000.
        if self.kind=='normalized_direct':
            return self.y_mean+self.y_sd*z
        gain=torch.clamp(self.gain_mean+self.gain_sd*z,min=0.)
        return best+gain

