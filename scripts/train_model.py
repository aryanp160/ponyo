"""Optional supervised model-training experiment."""
from __future__ import annotations
import argparse,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from PIL import Image
from ponyo.learned import CausalResidualModel,causal_context

class Tiles(Dataset):
    def __init__(self,root:Path,size:int=64)->None:
        self.files=sorted(p for p in root.rglob("*") if p.suffix.lower() in {".png",".bmp",".webp"})
        self.size=size
    def __len__(self)->int:return len(self.files)
    def __getitem__(self,index:int):
        with Image.open(self.files[index]) as im:
            arr=np.asarray(im.convert("RGB").resize((self.size,self.size)),dtype=np.float32)/255
        x=torch.from_numpy(arr).permute(2,0,1)
        y=torch.from_numpy((arr.mean(axis=2)*255).astype(np.int64))
        return x,y

def main()->None:
    parser=argparse.ArgumentParser()
    parser.add_argument("dataset",type=Path);parser.add_argument("--epochs",type=int,default=5)
    parser.add_argument("--batch-size",type=int,default=4);parser.add_argument("--seed",type=int,default=17)
    parser.add_argument("--output",type=Path,default=Path("artifacts/ponyo_model.pt"))
    args=parser.parse_args()
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    dataset=Tiles(args.dataset)
    if not len(dataset):raise SystemExit("No training images found")
    loader=DataLoader(dataset,batch_size=args.batch_size,shuffle=True)
    model=CausalResidualModel();optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3)
    criterion=nn.CrossEntropyLoss()
    for epoch in range(args.epochs):
        model.train();total=0.0
        for x,y in loader:
            logits=model(causal_context(x));loss=criterion(logits,y)
            optimizer.zero_grad();loss.backward();optimizer.step();total+=float(loss.item())
        print(f"epoch={epoch+1} loss={total/len(loader):.6f}")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"state_dict":model.state_dict(),"seed":args.seed},args.output)

if __name__=="__main__":main()
