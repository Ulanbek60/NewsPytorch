import torch
import torch.nn as nn
from torchtext.vocab import Vocab
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
from torchtext.vocab import Vocab

classes = ["world", "sports", "business", "Science"]


class CheckNews(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 64)
        self.lstm = nn.LSTM(64, 128, batch_first=True)
        self.lin = nn.Linear(128, 4)

    def forward(self, text):
        text = self.emb(text)
        _, (h_n, _) = self.lstm(text)
        h_n = h_n.squeeze(0)
        out = self.lin(h_n)
        return out

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

stoi = torch.load("vocab_news.pth")
vocab = Vocab(stoi)

model = CheckNews(len(vocab)).to(device)
model.load_state_dict(torch.load('model_news.pth', map_location=device))
model.eval()



class TextIn(BaseModel):
    text: str
def preprocess(text: str):
    tokens = text.lower().split()
    ids = [vocab[token] for token in tokens]
    return torch.tensor([ids], dtype=torch.int64, device=device)


news_app = FastAPI()

@news_app.post("/predict")
def predict(item: TextIn):
    x = preprocess(item.text)
    with torch.no_grad():
        pred = model(x)
        label = torch.argmax(pred, dim=1).item()
    return {"label": classes[label]}



if __name__ == "__main__":
    uvicorn.run(news_app, host='127.0.0.1', port=8001)