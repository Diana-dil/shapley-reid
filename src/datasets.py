from PIL import Image
from torch.utils.data import Dataset
class ReIDImageDataset(Dataset):
    def __init__(self, records, transform): self.records=records; self.transform=transform
    def __len__(self): return len(self.records)
    def __getitem__(self, i):
        r=self.records[i]; img=Image.open(r.path).convert('RGB')
        return {'image':self.transform(img),'pid':r.pid,'camid':r.camid,'path':r.path}
