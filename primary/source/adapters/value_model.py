"""Compact action-conditioned response/outcome estimator for development.

The current-view dataset is a preliminary learning-curve point. This module
does not assert that missing multi-view/action coverage has been supplied.
"""
import torch

class ResponseNetwork(torch.nn.Sequential):
    def __init__(self,features):
        super().__init__(torch.nn.Linear(features,32),torch.nn.Tanh(),torch.nn.Linear(32,4))
        self.mask_post_response_action=features>=20
    def forward(self,x):
        if self.mask_post_response_action:
            x=x.clone();x[:,19]=0.
        return super().forward(x)

class ResponseCritic(torch.nn.Module):
    def __init__(self,features):
        super().__init__()
        self.response=ResponseNetwork(features)
        self.critic=torch.nn.Sequential(torch.nn.Linear(features+3+4,48),torch.nn.Tanh(),torch.nn.Linear(48,32),torch.nn.Tanh(),torch.nn.Linear(32,5 if features>=20 else 4))

    def outcome(self,x,branch,outcome):
        if x.shape[1]>=20:
            x=x.clone();x[:,15:19]=x[:,15:19]*(1-branch[:,2:3])
        return self.critic(torch.cat([x,branch,outcome],dim=-1))

    def expected(self,x,branch_id,temperatures,response_temperature=1.):
        n=len(x);branch=torch.nn.functional.one_hot(torch.full((n,),branch_id,device=x.device),3).float()
        temperatures=torch.as_tensor(temperatures,device=x.device,dtype=x.dtype)
        if branch_id!=0:
            return (self.outcome(x,branch,torch.zeros(n,4,device=x.device))/temperatures).sigmoid()
        probabilities=(self.response(x)/response_temperature).softmax(-1);values=[]
        for outcome_id in range(4):
            outcome=torch.nn.functional.one_hot(torch.full((n,),outcome_id,device=x.device),4).float()
            values.append((self.outcome(x,branch,outcome)/temperatures).sigmoid())
        return (torch.stack(values,dim=1)*probabilities[:,:,None]).sum(1)
