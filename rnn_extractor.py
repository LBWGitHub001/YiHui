import torch
import torch.nn as nn


class RNNFeatureExtractor(nn.Module):
    def __init__(self, window_size, group_indices,
                 rnn_type='gru', hidden_dim=128, num_layers=2,
                 dropout=0.3, bidirectional=True):
        super().__init__()
        self.window_size = window_size
        input_features = sum(len(gi) for gi in group_indices)

        rnn_cls = nn.GRU if rnn_type == 'gru' else nn.LSTM
        self.rnn = rnn_cls(
            input_size=input_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True,
        )
        self.rnn_type = rnn_type
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self._output_dim = hidden_dim * (2 if bidirectional else 1)

    def _extract_hidden(self, h_n):
        if self.rnn_type == 'lstm':
            h_n = h_n[0]
        if self.bidirectional:
            forward_h = h_n[-2, :, :]
            backward_h = h_n[-1, :, :]
            return torch.cat([forward_h, backward_h], dim=-1)
        return h_n[-1]

    def forward_stateful(self, x, h0=None):
        B = x.size(0)
        if x.dim() == 2:
            x = x.view(B, self.window_size, -1)
        out, h_n = self.rnn(x, h0)
        return self._extract_hidden(h_n), h_n

    def forward(self, x):
        feats, _ = self.forward_stateful(x, h0=None)
        return feats

    @property
    def output_dim(self):
        return self._output_dim
