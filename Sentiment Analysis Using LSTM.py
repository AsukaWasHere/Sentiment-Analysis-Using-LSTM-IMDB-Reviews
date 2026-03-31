import torch
import torchvision 
from datasets import load_dataset
import nltk
from nltk.tokenize import word_tokenize
import string
from collections import Counter
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torchvision.models as models
import time
import re

# Loading the data using dataset module from hugging face datasets which removes the need to manually edit the csv files
dataset = load_dataset("imdb")
train_data = dataset["train"]
test_data = dataset["test"]

sample_text = train_data[0]["text"]

# Tokenization 
def clean_text(text):
    text = re.sub(r'<.*?>', '', text) # remove html
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text
# build vocab

counter = Counter()

for sample in train_data:
    text = clean_text(sample["text"])
    tokens = word_tokenize(text)
    counter.update(tokens)

vocab = {"<PAD>" : 0, "<UNK>":1}

max_vocab_size = 25000

for word,freq in counter.most_common(max_vocab_size -2):
    vocab[word] = len(vocab)

def text_to_indices(text, vocab):

    tokens = word_tokenize(clean_text(text))
    return [vocab.get(token, vocab["<UNK>"]) for token in tokens]  # Review Logic

MAX_LEN = 300

def pad_sequence(seq, max_len):
    if len(seq) < max_len:
        seq = seq + [vocab["<PAD>"]] * (max_len - len(seq))
    else:
        seq = seq[:max_len]
    return seq

train_list = list(train_data)
test_list = list(test_data)

class CustomDataset(Dataset):

    def __init__(self , data, vocab):
        self.data = data
        self.vocab = vocab

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, index):
        text = self.data[index]["text"] 
        label = self.data[index]["label"]

        indices = text_to_indices(text, self.vocab)
        padded = pad_sequence(indices, MAX_LEN)

        return torch.tensor(padded, dtype=torch.long), torch.tensor(label, dtype=torch.float)
    
train_dataset = CustomDataset(train_list, vocab)
test_dataset = CustomDataset(test_list, vocab)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64)

class LSTMModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 100)
        self.lstm = nn.LSTM(100, 256, batch_first=True)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(256,1)
    
    def forward(self, x):
        embedded = self.embedding(x)                      # (batch, seq_len, embed_dim)

        output_seq, (hidden, cell) = self.lstm(embedded) # hidden: (num_layers, batch, hidden_size)

        hidden = hidden[-1]                               # (batch, hidden_size)
        hidden = self.dropout(hidden)                     # Apply dropout

        output = self.fc(hidden)                          # (batch, 1)
        
        return output
    
model = LSTMModel(len(vocab))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model.to(device)


learning_rate = 0.001

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr = learning_rate)

epochs = 20

# training loop s

for epoch in range(epochs):
    model.train()
    total_loss = 0

    for batch_x, batch_y in train_loader:

        batch_x, batch_y = batch_x.to(device), batch_y.to(device)

        optimizer.zero_grad()

        output = model(batch_x).squeeze()

        loss = criterion(output, batch_y)

        loss.backward()

        optimizer.step()

        total_loss = total_loss + loss.item()
    
    print(f'Epoch: {epoch + 1}, loss: {total_loss:.4f}')

# prediction 

model.eval()
correct = 0
total = 0

with torch.no_grad():
    for batch_x, batch_y in test_loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        outputs = model(batch_x).squeeze()
        predictions = torch.sigmoid(outputs) > 0.5

        correct += (predictions == batch_y).sum().item()
        total += batch_y.size(0)
        
    accuracy = correct / total
    print("Test Accuracy: ", accuracy)
