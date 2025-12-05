'''
* @name: LESCTsubNets.py
* @description: Vector-version Basic layer of LESCT.
  All modules accept and return vectors of shape (b, d).
'''
import torch
from torch import nn, einsum
from einops import rearrange, repeat
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence

def pair(t):
    return t if isinstance(t, tuple) else (t, t)

# -------------------------
# PreNorm wrappers (vector)
# -------------------------
class PreNormForward(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn
    def forward(self, x, **kwargs):
        # x: (b, d)
        return self.fn(self.norm(x), **kwargs)

class PreNormAttention(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_k = nn.LayerNorm(dim)
        self.norm_v = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, q, k, v, **kwargs):
        # q,k,v: (b, d)
        q = self.norm_q(q)
        k = self.norm_k(k)
        v = self.norm_v(v)
        return self.fn(q, k, v)

class PreNormAHL(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.norm4 = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, h_t, h_a, h_hyper):
        # all inputs: (b, d)
        h_t = self.norm1(h_t)
        h_a = self.norm2(h_a)
        h_hyper = self.norm4(h_hyper)
        return self.fn(h_t, h_a, h_hyper)

# -------------------------
# FeedForward (vector)
# -------------------------
class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout = 0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        # x: (b, d)
        return self.net(x)

# -------------------------
# Attention (vector)
# - treat feature dim as concatenation of heads
# - produce attention weights across heads (softmax over head axis)
# - weight v per head and concat
# -------------------------
class Attention(nn.Module):
    def __init__(self, dim, heads = 8, dim_head = 64, dropout = 0.):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.dim_head = dim_head
        self.scale = dim_head ** -0.5

        self.attend = nn.Softmax(dim = 1)  # softmax over heads
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, q, k, v):
        """
        q, k, v: (b, d)
        return: (b, d)
        Implementation detail:
            - project to (b, inner_dim) then reshape to (b, h, d_head)
            - compute per-head similarity via dot product -> (b, h)
            - softmax across heads -> weights (b, h, 1)
            - multiply weights with v_heads -> (b, h, d_head)
            - flatten heads -> (b, inner_dim) -> to_out -> (b, d)
        """
        b = q.shape[0]
        h = self.heads

        q_proj = self.to_q(q)  # (b, inner_dim)
        k_proj = self.to_k(k)
        v_proj = self.to_v(v)

        # split heads
        qh = rearrange(q_proj, 'b (h d) -> b h d', h=h)
        kh = rearrange(k_proj, 'b (h d) -> b h d', h=h)
        vh = rearrange(v_proj, 'b (h d) -> b h d', h=h)

        # per-head similarity (dot over head-dim)
        dots = (qh * kh).sum(dim=-1) * self.scale  # (b, h)
        attn = self.attend(dots)  # (b, h)
        attn = attn.unsqueeze(-1)  # (b, h, 1)

        # weighted sum of v per head, keep head structure
        out_heads = attn * vh  # (b, h, d_head)
        out = rearrange(out_heads, 'b h d -> b (h d)')  # (b, inner_dim)

        return self.to_out(out)  # (b, d)

# -------------------------
# LanguageEnhancementEncoderr (vector version)
# - Replaces token-level attention with vector-level multi-head style interactions
# - returns updated h_hyper and (optionally) attention arrays per layer
# -------------------------language enhancement layer
class LanguageEnhancementLayer(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads

        self.heads = heads
        self.dim_head = dim_head
        self.scale = dim_head ** -0.5

        # projections
        self.to_q_text = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv_audio = nn.Linear(dim, inner_dim, bias=False)
        self.to_q_hyper = nn.Linear(dim, inner_dim, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim, bias=True),
            nn.Dropout(dropout)
        )

        # softmax across heads
        self.attend = nn.Softmax(dim=1)

    def forward(self, h_t, h_a, h_hyper):
        """
        Inputs: h_t, h_a, h_hyper all are (b, d)
        Outputs: updated h_hyper (b, d), attn_audio (b, h), attn_audio_hyper (b, h)
        """
        b = h_t.shape[0]
        h = self.heads

        # text-query vs audio-key/value
        q_text = self.to_q_text(h_t)  # (b, inner_dim)
        k_audio = self.to_kv_audio(h_a)  # (b, inner_dim)
        v_audio = self.to_kv_audio(h_a)  # (b, inner_dim)

        q_text_h = rearrange(q_text, 'b (h d) -> b h d', h=h)
        k_audio_h = rearrange(k_audio, 'b (h d) -> b h d', h=h)
        v_audio_h = rearrange(v_audio, 'b (h d) -> b h d', h=h)

        dots_audio = (q_text_h * k_audio_h).sum(dim=-1) * self.scale  # (b, h)
        attn_audio = self.attend(dots_audio)  # (b, h)
        attn_audio_w = attn_audio.unsqueeze(-1)  # (b, h, 1)
        out_audio_heads = attn_audio_w * v_audio_h  # (b, h, d_head)
        out_audio = rearrange(out_audio_heads, 'b h d -> b (h d)')  # (b, inner_dim)

        # h_hyper-query vs audio-key/value
        q_hyper = self.to_q_hyper(h_hyper)  # (b, inner_dim)
        q_hyper_h = rearrange(q_hyper, 'b (h d) -> b h d', h=h)

        dots_audio_hyper = (q_hyper_h * k_audio_h).sum(dim=-1) * self.scale  # (b, h)
        attn_audio_hyper = self.attend(dots_audio_hyper)  # (b, h)
        attn_audio_hyper_w = attn_audio_hyper.unsqueeze(-1)  # (b, h, 1)
        out_audio_hyper_heads = attn_audio_hyper_w * v_audio_h  # (b, h, d_head)
        out_audio_hyper = rearrange(out_audio_hyper_heads, 'b h d -> b (h d)')  # (b, inner_dim)

        # combine and project
        h_hyper_shift = self.to_out(out_audio + out_audio_hyper)  # (b, d)
        h_hyper = h_hyper + h_hyper_shift  # residual

        return h_hyper, attn_audio, attn_audio_hyper

# -------------------------
# LanguageEnhancementEncoder (vector)
# -------------------------
class LanguageEnhancementEncoder(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, dropout=0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            layer = LanguageEnhancementLayer(dim, heads=heads, dim_head=dim_head, dropout=dropout)
            self.layers.append(nn.ModuleList([PreNormAHL(dim, layer)]))

    def forward(self, h_t_list, h_a, h_hyper):
        """
        h_t_list: list of length depth, each element (b, d) (text vectors per layer)
        h_a, h_hyper: (b, d)
        returns: h_hyper (b, d), attn_audio_list (list of (b,h)), attn_audio_hyper_list (list of (b,h))
        """
        attn_audio_list = []
        attn_audio_hyper_list = []
        for i, attn in enumerate(self.layers):
            h_hyper, attn_audio, attn_audio_hyper = attn[0](h_t_list[i], h_a, h_hyper)
            h_hyper = h_hyper  # updated
            attn_audio_list.append(attn_audio)
            attn_audio_hyper_list.append(attn_audio_hyper)
        return h_hyper

# -------------------------
# Transformer Encoder (vector)
# - each layer: PreNormAttention (vector) + FeedForward (vector)
# -------------------------
class TransformerEncoder(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout = 0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
            ff = FeedForward(dim, mlp_dim, dropout=dropout)
            self.layers.append(nn.ModuleList([PreNormAttention(dim, attn), PreNormForward(dim, ff)]))

    def forward(self, x, save_hidden=False):
        """
        x: (b, d)
        if save_hidden True: return list of hidden states per layer (including input)
        else: return final x (b, d)
        """
        if save_hidden:
            hidden_list = [x]
            for attn, ff in self.layers:
                x = attn(x, x, x) + x
                x = ff(x) + x
                hidden_list.append(x)
            return hidden_list
        else:
            for attn, ff in self.layers:
                x = attn(x, x, x) + x
                x = ff(x) + x
            return x

# -------------------------
# CrossTransformerEncoder (vector)
# -------------------------
class CrossTransformerEncoder(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout = 0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
            ff = FeedForward(dim, mlp_dim, dropout=dropout)
            self.layers.append(nn.ModuleList([PreNormAttention(dim, attn), PreNormForward(dim, ff)]))

    def forward(self, source_x, target_x):
        """
        source_x: (b, d)  -- keys/values
        target_x: (b, d)  -- queries
        """
        x = target_x
        for attn, ff in self.layers:
            tmp = attn(x, source_x, source_x)
            x = tmp + x
            x = ff(x) + x
        return x

# -------------------------
# Transformer (vector)
# -------------------------
class Transformer(nn.Module):
    def __init__(self, *, dim, depth, heads, mlp_dim, save_hidden=False, pool='cls', dim_head = 64, dropout = 0., emb_dropout = 0.):
        super().__init__()
        self.save_hidden = save_hidden
        self.dropout = nn.Dropout(emb_dropout)
        self.encoder = TransformerEncoder(dim, depth, heads, dim_head, mlp_dim, dropout)
        self.pool = pool
        self.to_latent = nn.Identity()

    def forward(self, x):
        """
        x: (b, d)
        """
        x = self.dropout(x)
        x = self.encoder(x, self.save_hidden)
        return x

# -------------------------
# CrossTransformer (vector)
# -------------------------
class CrossTransformer(nn.Module):
    def __init__(self, *, dim, depth, heads, mlp_dim, pool = 'cls', dim_head = 64, dropout = 0., emb_dropout = 0.):
        super().__init__()
        self.dropout = nn.Dropout(emb_dropout)
        self.CrossTransformerEncoder = CrossTransformerEncoder(dim, depth, heads, dim_head, mlp_dim, dropout)
        self.pool = pool

    def forward(self, source_x, target_x):
        """
        source_x: (b, d)
        target_x: (b, d)
        """
        source_x = self.dropout(source_x)
        target_x = self.dropout(target_x)
        x_s2t = self.CrossTransformerEncoder(source_x, target_x)
        return x_s2t

# -------------------------
# MLP blocks (vector)
# -------------------------
class MLP_block(nn.Module):
    def __init__(self, input_size, hidden_size, dropout=0.5):
        super().__init__()
        # This block now works on (b, d) and returns residual output
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, input_size),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        # x: (b, d)
        return x + self.net(x)

# -------------------------
# BimG (vector)
# -------------------------
class BimG(nn.Module):
    """
    Reworked communicator: inputs and outputs are (b, d).
    It simply applies channel MLP (residual) depth times.
    """
    def __init__(self, d_model, hidden_size, depth=1, dropout=0.5):
        super(BimG, self).__init__()
        self.depth = depth
        self.blocks = nn.ModuleList([MLP_block(d_model, hidden_size, dropout=dropout) for _ in range(depth)])

    def forward(self, x):
        # x: (b, d)
        for blk in self.blocks:
            x = blk(x)
        return x

# -------------------------
# AuViSubNet (vector)
# -------------------------
class AuViSubNet(nn.Module):
    def __init__(self, in_size, hidden_size, out_size, num_layers=1, dropout=0.2, bidirectional=False):
        '''
        Args:
            in_size: input dimension
            hidden_size: hidden layer dimension
            num_layers: specify the number of layers of LSTMs.
            dropout: dropout probability
            bidirectional: specify usage of bidirectional LSTM
        Output:
            (return value in forward) a tensor of shape (batch_size, out_size)
        '''
        super(AuViSubNet, self).__init__()
        self.rnn = nn.LSTM(in_size, hidden_size, num_layers=num_layers, dropout=dropout, bidirectional=bidirectional, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.linear_1 = nn.Linear(hidden_size, out_size)

    def forward(self, x, lengths):
        '''
        x: (batch_size, sequence_len, in_size)
        '''

        lengths = lengths.cpu()

        packed_sequence = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        _, final_states = self.rnn(packed_sequence)
        h = self.dropout(final_states[0].squeeze())
        y_1 = self.linear_1(h)
        return y_1

# -------------------------
# Utility helpers to convert seq<->vec when required
# - collapse_seq_to_vec: (b, n, d) -> (b, d)
# - expand_vec_to_seq: (b, d) -> (b, n, d)  (repeat OR project)
# -------------------------
def collapse_seq_to_vec(x, method='mean'):
    """
    x: (b, n, d) or (b, d)
    returns (b, d)
    method: 'mean' or 'cls'
    """
    if x is None:
        return None
    if x.dim() == 2:
        return x
    if method == 'mean':
        return x.mean(dim=1)
    elif method == 'cls':
        return x[:, 0, :]
    else:
        raise ValueError("method must be 'mean' or 'cls'")

def expand_vec_to_seq(x, n, method='repeat', proj_layer=None):
    """
    x: (b, d)
    returns (b, n, d_out)
    method:
      - 'repeat': repeat x across n -> (b, n, d)
      - 'project': use provided proj_layer (nn.Linear) to map x -> (b, n*d_out) then reshape
    proj_layer (optional): nn.Linear(d, n * d_out)
    """
    if x is None:
        return None
    if x.dim() == 3:
        return x
    if method == 'repeat':
        return x.unsqueeze(1).repeat(1, n, 1)
    elif method == 'project':
        if proj_layer is None:
            raise ValueError("proj_layer must be provided for method 'project'")
        out = proj_layer(x)  # (b, n * d_out)
        b = x.shape[0]
        _, nd = out.shape
        d_out = nd // n
        return out.view(b, n, d_out)
    else:
        raise ValueError("method must be 'repeat' or 'project'")
    

