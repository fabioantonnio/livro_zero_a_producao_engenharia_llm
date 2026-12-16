"""
Seq2Seq com Attention Aditiva (Bahdanau) - do zero
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class BahdanauAttention(nn.Module):
    """Attention Aditiva: score = v^T tanh(W1 h_enc + W2 s_dec)"""
    
    def __init__(self, enc_hidden_size: int, dec_hidden_size: int, attn_dim: int = 256):
        super().__init__()
        self.W1 = nn.Linear(enc_hidden_size, attn_dim, bias=False)
        self.W2 = nn.Linear(dec_hidden_size, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)
    
    def forward(
        self,
        encoder_outputs: torch.Tensor,    # (B, T_enc, H_enc)
        decoder_hidden: torch.Tensor,     # (B, H_dec) ou (num_layers, B, H_dec)
        mask: Optional[torch.Tensor] = None,  # (B, T_enc) bool, True=valid
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Retorna: (context_vector, attention_weights)
        context: (B, H_enc), attn_weights: (B, T_enc)
        """
        if decoder_hidden.dim() == 3:
            decoder_hidden = decoder_hidden[-1]
        
        enc_proj = self.W1(encoder_outputs)          # (B, T_enc, attn_dim)
        dec_proj = self.W2(decoder_hidden).unsqueeze(1)  # (B, 1, attn_dim)
        
        scores = self.v(torch.tanh(enc_proj + dec_proj)).squeeze(-1)  # (B, T_enc)
        
        if mask is not None:
            scores = scores.masked_fill(~mask, -1e9)
        
        attn_weights = F.softmax(scores, dim=-1)  # (B, T_enc)
        
        context = torch.bmm(attn_weights.unsqueeze(1), encoder_outputs).squeeze(1)  # (B, H_enc)
        
        return context, attn_weights


class EncoderRNN(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_size: int,
        num_layers: int = 2,
        bidirectional: bool = True,
        dropout: float = 0.3,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.rnn = nn.GRU(
            embed_dim, hidden_size, num_layers,
            bidirectional=bidirectional, dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, src: torch.Tensor, lengths: torch.Tensor):
        embedded = self.dropout(self.embedding(src))
        packed = nn.utils.rnn.pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        outputs, hidden = self.rnn(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(outputs, batch_first=True)
        return outputs, hidden


class DecoderRNN(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        enc_hidden_size: int,
        dec_hidden_size: int,
        num_layers: int = 2,
        dropout: float = 0.3,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.attention = BahdanauAttention(enc_hidden_size, dec_hidden_size)
        self.rnn = nn.GRU(
            embed_dim + enc_hidden_size, dec_hidden_size, num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        self.fc_out = nn.Linear(dec_hidden_size + enc_hidden_size + embed_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        input_token: torch.Tensor,        # (B, 1)
        hidden: torch.Tensor,             # (num_layers, B, H_dec)
        encoder_outputs: torch.Tensor,    # (B, T_enc, H_enc)
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        
        embedded = self.dropout(self.embedding(input_token))  # (B, 1, E)
        
        context, attn_weights = self.attention(encoder_outputs, hidden, mask)
        
        rnn_input = torch.cat([embedded, context.unsqueeze(1)], dim=-1)
        
        output, hidden = self.rnn(rnn_input, hidden)
        
        pred_input = torch.cat([output.squeeze(1), context, embedded.squeeze(1)], dim=-1)
        prediction = self.fc_out(pred_input)
        
        return prediction, hidden, attn_weights


class Seq2Seq(nn.Module):
    def __init__(self, encoder: EncoderRNN, decoder: DecoderRNN, device: torch.device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
        
        self.bridge = nn.Linear(
            encoder.rnn.hidden_size * (2 if encoder.rnn.bidirectional else 1),
            decoder.rnn.hidden_size
        )
    
    def forward(
        self,
        src: torch.Tensor,
        src_lengths: torch.Tensor,
        trg: torch.Tensor,
        teacher_forcing_ratio: float = 0.5,
    ) -> torch.Tensor:
        batch_size = src.shape[0]
        trg_len = trg.shape[1]
        vocab_size = self.decoder.fc_out.out_features
        
        encoder_outputs, encoder_hidden = self.encoder(src, src_lengths)
        
        # Bridge generalizado (bidirecional ou não)
        num_layers = self.encoder.rnn.num_layers
        enc_hidden_size = self.encoder.rnn.hidden_size
        is_bidirectional = self.encoder.rnn.bidirectional
        
        if is_bidirectional:
            encoder_hidden = encoder_hidden.view(
                num_layers, 2, batch_size, enc_hidden_size
            )
            encoder_hidden = torch.cat(
                [encoder_hidden[:, 0], encoder_hidden[:, 1]], dim=-1
            )
        else:
            encoder_hidden = encoder_hidden.view(
                num_layers, batch_size, enc_hidden_size
            )
        encoder_hidden = self.bridge(encoder_hidden)
        
        # Máscara de padding para attention (True = válido)
        mask = (src != self.encoder.embedding.padding_idx)  # (B, src_len)
        
        outputs = torch.zeros(batch_size, trg_len - 1, vocab_size, device=self.device)
        
        input_token = trg[:, 0:1]
        
        hidden = encoder_hidden
        
        for t in range(1, trg_len):
            prediction, hidden, _ = self.decoder(input_token, hidden, encoder_outputs, mask=mask)
            outputs[:, t-1] = prediction
            
            # Teacher forcing por amostra (não batch inteiro)
            teacher_force = torch.rand(batch_size, device=self.device) < teacher_forcing_ratio
            next_token_pred = prediction.argmax(-1, keepdim=True)  # (B, 1)
            next_token_true = trg[:, t:t+1]  # (B, 1)
            input_token = torch.where(teacher_force.unsqueeze(-1), next_token_true, next_token_pred)
        
        return outputs