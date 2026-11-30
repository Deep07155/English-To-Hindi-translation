import json
from pathlib import Path
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from tokenizers import Tokenizer

ARTIFACT_DIR = Path(__file__).resolve().parent / 'model_resources'
REQUIRED = ('config.json', 'english_tokenizer.json', 'hindi_tokenizer.json', 'bilstm_luong_model.pth')

class Encoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.pad = c['pad_id']
        self.embedding = nn.Embedding(c['en_vocab_size'], c['embed_size'], padding_idx=self.pad)
        self.dropout = nn.Dropout(c['dropout'])
        self.lstm = nn.LSTM(c['embed_size'], c['encoder_hidden_size_per_direction'], c['num_layers'], dropout=c['dropout'], batch_first=True, bidirectional=True)
    def forward(self, x):
        lengths = (x != self.pad).sum(dim=1).cpu()
        packed = pack_padded_sequence(self.dropout(self.embedding(x)), lengths, batch_first=True, enforce_sorted=False)
        output, (hidden, cell) = self.lstm(packed)
        output, _ = pad_packed_sequence(output, batch_first=True, total_length=x.size(1))
        return output, torch.cat((hidden[0::2], hidden[1::2]), -1), torch.cat((cell[0::2], cell[1::2]), -1)

class LuongAttention(nn.Module):
    def forward(self, decoder_output, encoder_output, src_mask):
        scores = torch.bmm(decoder_output, encoder_output.transpose(1, 2))
        weights = torch.softmax(scores.masked_fill(~src_mask.unsqueeze(1), float('-inf')), dim=-1)
        return torch.bmm(weights, encoder_output), weights

class Decoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embedding = nn.Embedding(c['hi_vocab_size'], c['embed_size'], padding_idx=c['pad_id'])
        self.dropout = nn.Dropout(c['dropout'])
        self.lstm = nn.LSTM(c['embed_size'], c['hidden_size'], c['num_layers'], dropout=c['dropout'], batch_first=True)
        self.attention = LuongAttention()
        self.combine = nn.Linear(c['hidden_size'] * 2, c['hidden_size'])
        self.fc = nn.Linear(c['hidden_size'], c['hi_vocab_size'])
    def forward(self, x, hidden, cell, encoder_output, src_mask):
        output, (hidden, cell) = self.lstm(self.dropout(self.embedding(x)), (hidden, cell))
        context, _ = self.attention(output, encoder_output, src_mask)
        output = self.fc(self.dropout(torch.tanh(self.combine(torch.cat((output, context), -1)))))
        return output, hidden, cell

class Seq2Seq(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.encoder, self.decoder = Encoder(c), Decoder(c)
    def forward(self, src, trg):
        enc, h, cell = self.encoder(src)
        out, _, _ = self.decoder(trg, h, cell, enc, src != self.encoder.pad)
        return out

class Translator:
    def __init__(self, directory=ARTIFACT_DIR):
        directory = Path(directory)
        self.config = json.loads((directory / 'config.json').read_text())
        self.en = Tokenizer.from_file(str(directory / 'english_tokenizer.json'))
        self.hi = Tokenizer.from_file(str(directory / 'hindi_tokenizer.json'))
        c = self.config
        for tokenizer, key in [(self.en, 'en_vocab_size'), (self.hi, 'hi_vocab_size')]:
            if tokenizer.get_vocab_size() != c[key] or any(tokenizer.token_to_id(t) != c[k] for t,k in [('[PAD]','pad_id'),('[UNK]','unk_id'),('[SOS]','sos_id'),('[EOS]','eos_id')]):
                raise ValueError('Tokenizer and configuration do not match.')
        self.model = Seq2Seq(c)
        self.model.load_state_dict(torch.load(directory / 'bilstm_luong_model.pth', map_location='cpu', weights_only=True))
        self.model.eval()
    def count(self, sentence):
        return len(self.en.encode(sentence.strip().lower()).ids)
    @torch.inference_mode()
    def translate(self, sentence):
        c = self.config
        ids = self.en.encode(sentence.strip().lower()).ids
        if not sentence.strip(): raise ValueError('Enter an English sentence.')
        if len(ids) > c['max_len'] - 2: raise ValueError('Input is too long. Split it into shorter sentences.')
        ids = [c['sos_id']] + ids + [c['eos_id']]
        ids += [c['pad_id']] * (c['max_len'] - len(ids))
        src = torch.tensor([ids], dtype=torch.long)
        enc, h, cell = self.model.encoder(src)
        token = torch.tensor([[c['sos_id']]])
        result = []
        for _ in range(c['max_len'] - 1):
            out, h, cell = self.model.decoder(token, h, cell, enc, src != c['pad_id'])
            out[..., c['pad_id']] = out[..., c['sos_id']] = -float('inf')
            token = out.argmax(dim=-1)
            if token.item() == c['eos_id']: break
            result.append(token.item())
        return self.hi.decode(result, skip_special_tokens=True)
