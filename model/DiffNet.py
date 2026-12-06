
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from model.attention import MultiHeadAttention
from torch.autograd import Function


# input_ablation:
# - range_angle: 原始设计
# - no_diff_blocks: w/o DGCFA
VALID_INPUT_ABLATIONS = {
    'range_angle', 'only_angle', 'only_range', 'no_diff_blocks',
}
VALID_FUSION_MODES = 'concat'

# diff_mode:
# - default
# - no_diff: w/o Difference Guidance
# - no_cross_attention: w/o Cross-Frame Attention
VALID_DIFF_ABLATIONS = {
    'default', 'no_diff', 'no_cross_attention',
}


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 32):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
        self.pos_embedding = nn.Parameter(torch.randn(max_len, d_model))
        self.proj = nn.Linear(d_model * 2, d_model)

    def forward(self, x):
        B, T, L, D = x.shape
        pe = self.pos_embedding[:L, :].unsqueeze(0).unsqueeze(0)
        pe = pe.expand(B, T, L, D)
        x = torch.cat([x, pe], dim=-1)
        x = self.proj(x)
        return x


class CrossAttentionBlock(nn.Module):
    def __init__(self, hidden_size=16, heads=1, ff_dim=64, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=heads,
            dropout=dropout,
            bias=False,
            batch_first=True,
        )
        self.ln1 = nn.LayerNorm([32, hidden_size])
        self.ff = nn.Sequential(
            nn.Linear(hidden_size, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, hidden_size)
        )
        self.ln2 = nn.LayerNorm([32, hidden_size])

    def forward(self, q, k, v):
        attn_out, _ = self.attn(q, k, v)
        x = self.ln1(q + attn_out)
        ff_out = self.ff(x)
        out = self.ln2(x + ff_out)
        return out


class FrameDiff(nn.Module):
    def __init__(self, hidden_size=16, heads=1, out_dim=32, diff_mode='default',
                 use_main_experiment_fc=False):
        super().__init__()
        if diff_mode not in VALID_DIFF_ABLATIONS:
            raise ValueError(f'Unsupported diff_mode: {diff_mode}')
        self.diff_mode = diff_mode
        self.use_main_experiment_fc = use_main_experiment_fc and diff_mode == 'default'
        # 这里的 diff_mode 就对应你图里的 “diff module 设计消融”。
        # no_cross_attention 不实例化注意力块，确保该消融既不执行注意力，
        # 也不保留不会参与训练的 CrossAttentionBlock 参数。
        self.layers = nn.ModuleList([]) if diff_mode == 'no_cross_attention' else nn.ModuleList([
            CrossAttentionBlock(hidden_size, heads, hidden_size * 2, 0.0)
            for _ in range(1)
        ])
        # self.fc_pre = nn.Sequential(
        #     nn.Linear(hidden_size, hidden_size),
        #     nn.LayerNorm(hidden_size),
        #     nn.GELU(),
        #     nn.Linear(hidden_size, hidden_size),
        #     nn.LayerNorm(hidden_size),
        # ) if self.use_main_experiment_fc else None
        # self.fc_temp = nn.Sequential(
        #     nn.Linear(hidden_size, hidden_size),
        #     nn.LayerNorm(hidden_size),
        #     nn.GELU(),
        #     nn.Linear(hidden_size, hidden_size),
        #     nn.LayerNorm(hidden_size),
        # ) if self.use_main_experiment_fc else None
        self.fc = nn.Sequential(
            nn.Flatten(start_dim=-2),
            nn.Linear(32 * hidden_size, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
        )
        self.ln = nn.LayerNorm(out_dim)

    def _build_query(self, x_pre, x_temp):
        # x_pre = f_t, x_temp = f_t+1
        if self.diff_mode == 'default':
            # if self.use_main_experiment_fc:
            #     return self.fc_pre(x_pre) - self.fc_temp(x_temp)
            return x_pre - x_temp
        if self.diff_mode == 'no_cross_attention':
            return x_pre - x_temp
        if self.diff_mode == 'no_diff':
            return x_temp
        raise RuntimeError(f'Unexpected diff_mode: {self.diff_mode}')

    def forward(self, x):
        bsz, steps, height, dim = x.shape
        x_pre = x[:, :-1].reshape(bsz * (steps - 1), height, dim)
        x_temp = x[:, 1:].reshape(bsz * (steps - 1), height, dim)
        q = self._build_query(x_pre, x_temp)
        for layer in self.layers:
            q = layer(q, x_temp, x_temp)
        x_diff = self.fc(q)
        x_diff = x_diff.view(bsz, (steps - 1), -1)
        return x_diff


class RAMLP(nn.Module):
    def __init__(self, in_size, out_size):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_size, in_size // 2),
            nn.LayerNorm([32, in_size // 2]),
            nn.GELU(),
            nn.Linear(in_size // 2, in_size // 2),
            nn.LayerNorm([32, in_size // 2]),
            nn.GELU(),
            nn.Linear(in_size // 2, out_size),
            nn.LayerNorm([32, out_size]),
            nn.Dropout(0.2),
        )

    def forward(self, x):
        x = self.mlp(x)
        return x


class TempATT(nn.Module):
    def __init__(self, hidden_size, heads, dropout=0.2):
        super().__init__()
        self.mha = MultiHeadAttention(
            query_size=hidden_size,
            key_size=hidden_size,
            value_size=hidden_size,
            num_hidden=hidden_size,
            num_heads=heads,
            dropout=dropout,
            bias=False
        )
        self.norm1 = nn.BatchNorm1d(hidden_size)
        self.norm2 = nn.BatchNorm1d(hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 4, hidden_size)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, k, kv, data_lens):
        attn_out = self.mha(k, kv, kv, data_lens)
        k = k + self.dropout(attn_out)
        #k = torch.squeeze(k)
        k = torch.squeeze(k, dim=1)
        k = self.norm1(k)
        return k


class DiffGes(nn.Module):
    def __init__(self, in_channels, num_classes, image_hw=(32, 32), hidden_dim=64, num_att_layers=1,
                 input_ablation='range_angle', diff_mode='default', fusion_mode='concat'):
        super().__init__()
        if input_ablation not in VALID_INPUT_ABLATIONS:
            raise ValueError(f'Unsupported input_ablation: {input_ablation}')
        if diff_mode not in VALID_DIFF_ABLATIONS:
            raise ValueError(f'Unsupported diff_mode: {diff_mode}')
        if fusion_mode != VALID_FUSION_MODES:
            raise ValueError(f'Unsupported fusion_mode: {fusion_mode}')

        # input_ablation 对应你图里的 “模型输入消融”。
        self.input_ablation = input_ablation
        self.diff_mode = diff_mode
        self.fusion_mode = fusion_mode
        self.hidden_dim = hidden_dim
        self.is_main_experiment = (
            self.input_ablation == 'range_angle'
            and self.diff_mode == 'default'
            and self.fusion_mode == 'concat'
        )

        if self.input_ablation == 'no_diff_blocks':
            # 该消融不保留两个 diff 分支的参数，确保它们不会进入优化器。
            self.r_diff_blocks = None
            self.a_diff_blocks = None
        else:
            self.r_diff_blocks = nn.Sequential(
                RAMLP(image_hw[0], 32),
                PositionalEncoding(32, image_hw[1]),
                FrameDiff(
                    32,
                    1,
                    hidden_dim,
                    diff_mode=diff_mode,
                    use_main_experiment_fc=self.is_main_experiment,
                )
            )
            self.a_diff_blocks = nn.Sequential(
                RAMLP(image_hw[1], 32),
                PositionalEncoding(32, image_hw[0]),
                FrameDiff(
                    32,
                    1,
                    hidden_dim,
                    diff_mode=diff_mode,
                    use_main_experiment_fc=self.is_main_experiment,
                )
            )
        self.lstm_hidden = hidden_dim * 2
        # self.fc_fusion = nn.Sequential(
        #     nn.Linear(self.lstm_hidden, self.lstm_hidden),
        #     nn.LayerNorm(self.lstm_hidden),
        #     nn.GELU(),
        #     nn.Linear(self.lstm_hidden, self.lstm_hidden),
        # ) if self.is_main_experiment else None
        self.linear = nn.Linear(self.lstm_hidden, self.lstm_hidden)
        use_concat_fusion = self.input_ablation == 'range_angle'
        if self.input_ablation == 'no_diff_blocks':
            # 两个 2D 视图分别展平后直接拼接，默认维度为 2 * 32 * 32。
            feature_dim = 2 * image_hw[0] * image_hw[1]
            self.feature_proj = nn.Identity()
            lstm_input_size = feature_dim
        else:
            feature_dim = self.lstm_hidden if use_concat_fusion else hidden_dim
            self.feature_proj = nn.Identity() if feature_dim == self.lstm_hidden else nn.Sequential(
                nn.Linear(feature_dim, self.lstm_hidden),
                nn.LayerNorm(self.lstm_hidden),
            )
            lstm_input_size = self.lstm_hidden
        self.lstm = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=self.lstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=False
        )
        self.att = nn.ModuleList(
            [TempATT(self.lstm_hidden, 4) for _ in range(num_att_layers)]
        )
        self.fc = nn.Sequential(
            nn.Linear(self.lstm_hidden, 64),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Linear(64, num_classes)
        )

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Older checkpoints included parameters for inactive ablation branches.
        legacy_prefixes = tuple(prefix + name for name in (
            'ra_comb.', 'rai_conv.', 'rai_diff.', 'gated_fusion.', 'weighted_fusion.',
            'angle_range_raw_attn_fusion.', 'r_lstm.', 'a_lstm.', 'range_att_res_proj.',
        ))
        for key in tuple(state_dict):
            if key.startswith(legacy_prefixes) or key == prefix + 'angle_cls_scale':
                del state_dict[key]
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def _extract_frame_feature(self, x):
        if self.input_ablation == 'no_diff_blocks':
            # x: [B, T, range, angle]
            # 不经过 RAMLP、位置编码、FrameDiff 或交叉注意力。
            range_branch = torch.transpose(x, -2, -1).flatten(start_dim=-2)
            angle_branch = x.flatten(start_dim=-2)
            return torch.cat((range_branch, angle_branch), dim=-1)
        if self.input_ablation == 'only_range':
            return self.r_diff_blocks(torch.transpose(x, -2, -1))
        if self.input_ablation == 'only_angle':
            return self.a_diff_blocks(x)
        t_r = self.r_diff_blocks(torch.transpose(x, -2, -1))
        t_a = self.a_diff_blocks(x)
        fused = torch.cat((t_r, t_a), dim=-1)
        if self.is_main_experiment:
            fused = self.linear(fused)
        return fused

    def predict(self, x, lengths=None, need_hidden=False, need_frame=False):
        if self.input_ablation == 'no_diff_blocks':
            # 未做相邻帧差分，时间长度保持为原始 T。
            lengths = lengths.clamp(min=1)
        else:
            lengths = (lengths - 1).clamp(min=1)

        x = self._extract_frame_feature(x)
        frame_feat = x
        x = self.feature_proj(x)

        lengths_cpu = lengths.detach().to('cpu')
        packed = pack_padded_sequence(x, lengths_cpu, batch_first=True, enforce_sorted=False)
        out_packed, (hn, cn) = self.lstm(packed)
        last_hidden = hn[-1]
        output, _ = pad_packed_sequence(out_packed, batch_first=True)
        if self.input_ablation == 'no_diff_blocks':
            # 原始拼接特征没有可学习参数；用 LSTM 帧特征计算 frame contrastive loss。
            frame_feat = output
        last_hidden = last_hidden[:, None]
        for block in self.att:
            last_hidden = block(last_hidden, output, lengths)
        last_hidden = torch.squeeze(last_hidden, 1)
        out = self.fc(last_hidden)

        if need_hidden and need_frame:
            return out, last_hidden, frame_feat
        if need_hidden:
            return out, last_hidden
        if need_frame:
            return out, frame_feat
        return out

    def forward(self, x, lengths=None):
        return self.predict(x, lengths)


def frame_info_nce_loss(z1, z2, lengths, temperature=0.07, eps=1e-8):
    valid_lens = (lengths - 1).clamp(min=0)
    bsz, steps, dim = z1.shape
    device = z1.device
    t_idx = torch.arange(steps, device=device).unsqueeze(0).expand(bsz, steps)
    mask = t_idx < valid_lens.unsqueeze(1)
    z1v = z1[mask]
    z2v = z2[mask]
    if z1v.numel() == 0:
        return torch.tensor(0.0, device=device, dtype=z1.dtype)
    z1v = F.normalize(z1v, dim=-1)
    z2v = F.normalize(z2v, dim=-1)
    logits = (z1v @ z2v.t()) / temperature
    labels = torch.arange(logits.size(0), device=device)
    return F.cross_entropy(logits, labels)


def info_nce_loss(z1, z2, temperature=0.01):
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    logits = torch.matmul(z1, z2.t()) / temperature
    labels = torch.arange(logits.size(0), device=logits.device)
    loss = F.cross_entropy(logits, labels)
    return loss


def domain_contrastive_loss(feat, labels, domains, temperature=0.07, eps=1e-8):
    feat = F.normalize(feat, dim=-1)
    sim = torch.matmul(feat, feat.t()) / temperature
    bsz = labels.size(0)
    device = feat.device
    self_mask = torch.eye(bsz, dtype=torch.bool, device=device)
    label_eq = labels.unsqueeze(0) == labels.unsqueeze(1)
    domain_neq = domains.unsqueeze(0) != domains.unsqueeze(1)
    pos_mask = label_eq & domain_neq & (~self_mask)
    neg_mask = ~self_mask
    sim_max, _ = sim.max(dim=1, keepdim=True)
    sim = sim - sim_max.detach()
    exp_sim = torch.exp(sim) * neg_mask.float()
    denom = exp_sim.sum(dim=1, keepdim=True) + eps
    log_prob = sim - torch.log(denom)
    pos_mask_float = pos_mask.float()
    num_pos = pos_mask_float.sum(dim=1)
    mean_log_prob_pos = (log_prob * pos_mask_float).sum(dim=1) / (num_pos + eps)
    valid = num_pos > 0
    if valid.sum() == 0:
        return torch.tensor(0.0, device=device, dtype=feat.dtype)
    loss = -mean_log_prob_pos[valid].mean()
    return loss


class ContrastiveDiffGes(nn.Module):
    def __init__(self,
                 in_channels,
                 num_classes,
                 lr=0.001,
                 num_domains=6,
                 use_domain_adv=True,
                 lambda_frame=0.02,
                 lambda_dom=0.4,
                 lambda_nce=0.02,
                 domain_id_list=(0, 1, 2, 3, 4, 7),
                 input_ablation='range_angle',
                 diff_mode='default',
                 fusion_mode='concat'):
        super().__init__()
        self.model = DiffGes(
            in_channels,
            num_classes,
            input_ablation=input_ablation,
            diff_mode=diff_mode,
            fusion_mode=fusion_mode,
        )
        self.use_domain_adv = use_domain_adv
        self.lambda_frame = lambda_frame
        self.lambda_dom = lambda_dom
        self.lambda_nce = lambda_nce
        self.criterion = nn.CrossEntropyLoss()
        self.num_domains = num_domains
        self.register_buffer(
            'domain_id_list',
            torch.tensor(domain_id_list, dtype=torch.long)
        )
        feat_dim = self.model.fc[0].in_features
        opt_params = list(self.model.parameters())
        self.optimizer = optim.Adam(opt_params, lr=lr)

    def _map_domain_labels(self, raw_domains: torch.Tensor) -> torch.Tensor:
        mapped = torch.zeros_like(raw_domains)
        id_list = self.domain_id_list.tolist()
        for new_idx, raw_id in enumerate(id_list):
            mapped[raw_domains == raw_id] = new_idx
        return mapped

    def forward(self, labels, kwargs):
        # New interface:
        # (x, x_erasing, x_fill, lengths, domain_ids, environment_ids)
        # domain_ids control domain contrast; environment_ids select erasing/fill.
        if len(kwargs) == 6:
            x, x_erasing, x_fill, lengths, domain_ids, environment_ids = kwargs
        elif len(kwargs) == 5:
            # Backward compatibility with older loaders. The new RAI-Ges loader
            # always provides a separate environment_ids tensor.
            x, x_erasing, x_fill, lengths, domain_ids = kwargs
            environment_ids = domain_ids
        elif len(kwargs) == 4:
            x, x_erasing, x_fill, lengths = kwargs
            domain_ids = None
            environment_ids = None
        else:
            raise ValueError(f'Unexpected ContrastiveDiffGes input count: {len(kwargs)}')

        if self.use_domain_adv:
            if domain_ids is None or environment_ids is None:
                raise ValueError('Domain contrast requires both domain_ids and environment_ids')
            domain_ids = domain_ids.to(labels.device)
            environment_ids = environment_ids.to(labels.device)
        else:
            domain_ids = None

        logits, hidden = self.model.predict(x, lengths, need_hidden=True)
        class_loss = self.criterion(logits, labels)
        total_loss = class_loss
        contrast_loss = torch.tensor(0.0, device=labels.device)
        domain_ctr_loss = torch.tensor(0.0, device=labels.device)

        if self.training:
            logits_e, hidden_erasing, frame_erasing = self.model.predict(
                x_erasing, lengths, need_hidden=True, need_frame=True
            )
            logits_f, hidden_fill, frame_fill = self.model.predict(
                x_fill, lengths, need_hidden=True, need_frame=True
            )
            _, _, frame_orig = self.model.predict(x, lengths, need_hidden=True, need_frame=True)

            class_loss = 0.6 * class_loss + 0.4 * (
                self.criterion(logits_e, labels) + self.criterion(logits_f, labels)
            ) / 2

            total_loss = class_loss + self.lambda_nce * contrast_loss
            frame_ctr_loss = 0.0
            contrast_loss = 0.0
            if self.use_domain_adv:
                # Always select the augmentation branch from the sample's
                # physical environment, regardless of the split/domain type.
                noise_mask = environment_ids > 4
                clean_mask = ~noise_mask
                if noise_mask.any():
                    noisy_orig = frame_orig[noise_mask]
                    noisy_erase = frame_erasing[noise_mask]
                    frame_ctr_loss += F.mse_loss(noisy_orig, noisy_erase)
                    contrast_loss += info_nce_loss(hidden[noise_mask], hidden_erasing[noise_mask])
                if clean_mask.any():
                    clean_orig = frame_orig[clean_mask]
                    clean_fill = frame_fill[clean_mask]
                    frame_ctr_loss += F.mse_loss(clean_orig, clean_fill)
                    contrast_loss += info_nce_loss(hidden[clean_mask], hidden_fill[clean_mask])
            total_loss = total_loss + self.lambda_frame * frame_ctr_loss

            if self.use_domain_adv and domain_ids is not None:
                mapped_domains = self._map_domain_labels(domain_ids)
                domain_ctr_loss = domain_contrastive_loss(hidden, labels, mapped_domains)
                total_loss = total_loss + self.lambda_dom * domain_ctr_loss

            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()
            return logits, labels, total_loss

        return logits, labels, total_loss
