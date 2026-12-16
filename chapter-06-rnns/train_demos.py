"""
Demos de treino: Char-LM (Shakespeare) + Seq2Seq (PT-EN pequeno)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import requests
import os


class LanguageModel(nn.Module):
    """
    Language Model character-level ou word-level com RNN/LSTM/GRU.
    Suporta weight tying (embedding = output projection) e packed sequences.
    """
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 256,
        hidden_size: int = 512,
        num_layers: int = 2,
        rnn_type: str = 'lstm',  # 'rnn', 'lstm', 'gru'
        dropout: float = 0.2,
        tie_weights: bool = True,
        pad_idx: int = None,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.rnn_type = rnn_type.lower()
        self.tie_weights = tie_weights
        
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        
        if self.rnn_type == 'rnn':
            self.rnn = nn.RNN(
                embed_dim, hidden_size, num_layers,
                dropout=dropout if num_layers > 1 else 0,
                batch_first=True
            )
        elif self.rnn_type == 'lstm':
            self.rnn = nn.LSTM(
                embed_dim, hidden_size, num_layers,
                dropout=dropout if num_layers > 1 else 0,
                batch_first=True
            )
        elif self.rnn_type == 'gru':
            self.rnn = nn.GRU(
                embed_dim, hidden_size, num_layers,
                dropout=dropout if num_layers > 1 else 0,
                batch_first=True
            )
        else:
            raise ValueError(f"rnn_type deve ser 'rnn', 'lstm' ou 'gru', got {rnn_type}")
        
        self.dropout = nn.Dropout(dropout)
        
        if tie_weights:
            if embed_dim != hidden_size:
                raise ValueError("Para weight tying, embed_dim deve == hidden_size")
            self.fc_out = None
        else:
            self.fc_out = nn.Linear(hidden_size, vocab_size, bias=False)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.normal_(self.embedding.weight, mean=0, std=0.02)
        
        for name, param in self.rnn.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
                if 'lstm' in self.rnn_type.lower() and 'bias_ih' in name:
                    h = self.hidden_size
                    param.data[h:2*h].fill_(1.0)
        
        if self.fc_out is not None:
            nn.init.normal_(self.fc_out.weight, mean=0, std=0.02)
    
    def forward(self, x: torch.Tensor, hidden: torch.Tensor = None, lengths: torch.Tensor = None) -> tuple:
        if x.dim() == 2:
            x = self.embedding(x)
        
        x = self.dropout(x)
        
        if lengths is not None:
            x = nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            out, hidden = self.rnn(x, hidden)
            out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        else:
            out, hidden = self.rnn(x, hidden)
        
        out = self.dropout(out)
        
        if self.tie_weights:
            logits = out @ self.embedding.weight.t()
        else:
            logits = self.fc_out(out)
        
        return logits, hidden
    
    def generate(
        self,
        start_token: torch.Tensor,
        max_len: int = 200,
        temperature: float = 1.0,
        top_k: int = None,
        top_p: float = None,
        device: str = 'cpu',
    ) -> torch.Tensor:
        self.eval()
        generated = [start_token.item()]
        hidden = None
        
        with torch.no_grad():
            input_token = start_token.to(device).unsqueeze(0)
            
            for _ in range(max_len):
                logits, hidden = self.forward(input_token, hidden)
                logits = logits[0, -1] / temperature
                
                if top_k is not None:
                    topk_logits, topk_idx = logits.topk(top_k)
                    logits = torch.full_like(logits, -float('inf'))
                    logits[topk_idx] = topk_logits
                
                if top_p is not None:
                    sorted_logits, sorted_idx = logits.sort(descending=True)
                    cumsum = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
                    mask = cumsum > top_p
                    mask[..., 1:] = mask[..., :-1].clone()
                    mask[..., 0] = False
                    logits[sorted_idx[mask]] = -float('inf')
                
                probs = logits.softmax(dim=-1)
                next_token = torch.multinomial(probs, 1).item()
                
                generated.append(next_token)
                input_token = torch.tensor([[next_token]], device=device)
                
                if next_token == 2 or next_token >= self.vocab_size - 1:
                    break
        
        return torch.tensor(generated, device=device)


class CharDataset(Dataset):
    def __init__(self, text: str, seq_len: int = 100):
        self.chars = sorted(list(set(text)))
        self.pad_token = '<pad>'
        self.chars = [self.pad_token] + self.chars
        self.vocab_size = len(self.chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}
        self.seq_len = seq_len
        self.pad_idx = self.stoi[self.pad_token]
        
        self.data = torch.tensor([self.stoi[ch] for ch in text], dtype=torch.long)
    
    def __len__(self):
        return len(self.data) - self.seq_len
    
    def __getitem__(self, idx):
        chunk = self.data[idx:idx + self.seq_len + 1]
        x = chunk[:-1]
        y = chunk[1:]
        return x, y


def train_char_lm():
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    if not os.path.exists('shakespeare.txt'):
        print("Baixando Shakespeare...")
        text = requests.get(url).text
        with open('shakespeare.txt', 'w') as f:
            f.write(text)
    else:
        with open('shakespeare.txt', 'r') as f:
            text = f.read()
    
    dataset = CharDataset(text, seq_len=100)
    train_size = int(0.9 * len(dataset))
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, len(dataset) - train_size])
    
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = LanguageModel(
        vocab_size=dataset.vocab_size,
        embed_dim=512,
        hidden_size=512,
        num_layers=2,
        rnn_type='lstm',
        dropout=0.2,
        tie_weights=True,
    ).to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
    criterion = nn.CrossEntropyLoss(ignore_index=dataset.pad_idx)
    
    def evaluate(loader):
        model.eval()
        total_loss, total_tokens = 0.0, 0
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                logits, _ = model(x)
                loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))
                total_loss += loss.item() * y.numel()
                total_tokens += y.numel()
        return total_loss / total_tokens
    
    print("Treinando Char-LM...")
    for epoch in range(1, 11):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits, _ = model(x)
            loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        
        val_loss = evaluate(val_loader)
        ppl = torch.exp(torch.tensor(val_loss))
        print(f"Epoch {epoch:2d} | Val Loss: {val_loss:.4f} | Perplexity: {ppl:.2f}")
        scheduler.step()
    
    model.eval()
    with torch.no_grad():
        start = torch.tensor([[dataset.stoi['T']]], device=device)
        hidden = None
        generated = 'T'
        for _ in range(200):
            logits, hidden = model(start, hidden)
            probs = torch.softmax(logits[0, -1], dim=-1)
            next_token = torch.multinomial(probs, 1).item()
            generated += dataset.itos[next_token]
            start = torch.tensor([[next_token]], device=device)
    
    print(f"\nAmostra gerada:\n{generated[:500]}")
    return model, dataset


class TranslationDataset(Dataset):
    def __init__(self, pairs, src_vocab, tgt_vocab, max_len=50):
        self.pairs = pairs
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_len = max_len
    
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        src_text, tgt_text = self.pairs[idx]
        src_ids = [self.src_vocab.stoi.get(w, self.src_vocab.stoi[' ése']) for w in src_text.split()]
        tgt_ids = [self.tgt_vocab.stoi['<sos>']] + \
                  [self.tgt_vocab.stoi.get(w, self.tgt_vocab.stoi[' ése']) for w in tgt_text.split()] + \
                  [self.tgt_vocab.stoi['<eos>']]
        
        src_ids = src_ids[:self.max_len]
        tgt_ids = tgt_ids[:self.max_len]
        
        return torch.tensor(src_ids), torch.tensor(tgt_ids)


def collate_fn(batch, pad_idx=0):
    src_batch, tgt_batch = zip(*batch)
    src_batch = pad_sequence(src_batch, batch_first=True, padding_value=pad_idx)
    tgt_batch = pad_sequence(tgt_batch, batch_first=True, padding_value=pad_idx)
    src_lengths = (src_batch != pad_idx).sum(1)
    return src_batch, tgt_batch, src_lengths


PT_EN_PAIRS = [
    ("olá mundo", "hello world"),
    ("como vai você", "how are you"),
    ("eu gosto de programar", "i like to program"),
    ("aprendizado de máquina", "machine learning"),
    ("rede neural", "neural network"),
    ("obrigado", "thank you"),
    ("bom dia", "good morning"),
    ("boa noite", "good night"),
    ("até logo", "see you later"),
    ("qual é o seu nome", "what is your name"),
]

def build_vocab(texts, min_freq=1):
    from collections import Counter
    counter = Counter()
    for text in texts:
        counter.update(text.split())
    vocab = ['<pad>', ' ése', '<sos>', '<eos>'] + [w for w, c in counter.items() if c >= min_freq]
    stoi = {w: i for i, w in enumerate(vocab)}
    return type('Vocab', (), {'stoi': stoi, 'itos': vocab})()


def train_seq2seq():
    src_texts = [p[0] for p in PT_EN_PAIRS]
    tgt_texts = [p[1] for p in PT_EN_PAIRS]
    src_vocab = build_vocab(src_texts)
    tgt_vocab = build_vocab(tgt_texts)
    
    dataset = TranslationDataset(PT_EN_PAIRS, src_vocab, tgt_vocab)
    train_loader = DataLoader(dataset, batch_size=4, shuffle=True, 
                              collate_fn=lambda b: collate_fn(b, pad_idx=src_vocab.stoi['<pad>']))
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    encoder = EncoderRNN(
        vocab_size=len(src_vocab.itos), embed_dim=128, hidden_size=256,
        num_layers=2, bidirectional=True, dropout=0.2, pad_idx=src_vocab.stoi['<pad>']
    )
    decoder = DecoderRNN(
        vocab_size=len(tgt_vocab.itos), embed_dim=128, enc_hidden_size=512,
        dec_hidden_size=256, num_layers=2, dropout=0.2, pad_idx=tgt_vocab.stoi['<pad>']
    )
    model = Seq2Seq(encoder, decoder, device).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss(ignore_index=tgt_vocab.stoi['<pad>'])
    
    print("Treinando Seq2Seq...")
    for epoch in range(1, 21):
        model.train()
        total_loss = 0
        for src, trg, src_lengths in train_loader:
            src, trg = src.to(device), trg.to(device)
            src_lengths = src_lengths.to(device)
            
            optimizer.zero_grad()
            output = model(src, src_lengths, trg, teacher_forcing_ratio=0.5)
            
            loss = criterion(output.view(-1, output.size(-1)), trg[:, 1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        
        print(f"Epoch {epoch:2d} | Loss: {total_loss/len(train_loader):.4f}")
    
    model.eval()
    test_sentences = ["olá mundo", "eu gosto de aprender", "bom dia"]
    for sent in test_sentences:
        src_ids = [src_vocab.stoi.get(w, src_vocab.stoi[' ése']) for w in sent.split()]
        src = torch.tensor([src_ids], device=device)
        src_lengths = torch.tensor([len(src_ids)], device=device)
        batch_size = src.shape[0]
        mask = (src != src_vocab.stoi['<pad>'])
        
        with torch.no_grad():
            encoder_outputs, encoder_hidden = model.encoder(src, src_lengths)
            encoder_hidden = encoder_hidden.view(2, 2, 1, -1)
            encoder_hidden = torch.cat([encoder_hidden[:, 0], encoder_hidden[:, 1]], dim=-1)
            encoder_hidden = model.bridge(encoder_hidden)
            
            hidden = encoder_hidden
            input_token = torch.tensor([[tgt_vocab.stoi['<sos>']]], device=device)
            translated = []
            
            for _ in range(20):
                prediction, hidden, _ = model.decoder(input_token, hidden, encoder_outputs, mask=mask)
                next_token = prediction.argmax(-1)
                if batch_size == 1:
                    next_token_item = next_token.item()
                else:
                    next_token_item = next_token
                
                if isinstance(next_token_item, int) and next_token_item == tgt_vocab.stoi['<eos>']:
                    break
                
                if batch_size == 1:
                    translated.append(tgt_vocab.itos[next_token_item])
                else:
                    for b in range(batch_size):
                        tok = next_token[b].item()
                        if tok == tgt_vocab.stoi['<eos>']:
                            break
                        translated.append(tgt_vocab.itos[tok])
                
                input_token = next_token
        
        print(f"PT: {sent} -> EN: {' '.join(translated)}")


if __name__ == '__main__':
    # train_char_lm()
    train_seq2seq()