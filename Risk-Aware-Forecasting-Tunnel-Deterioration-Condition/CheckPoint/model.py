"""Base TVT (A0) for four-grade forecasting and transition-direction prediction."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class TVTConfig:
    d_model: int = 32
    heads: int = 4
    layers: int = 1
    ff_dim: int = 96
    dropout: float = .10
    ordinal_beta: float = .25
    learning_rate: float = .0008
    weight_decay: float = .0001
    batch_size: int = 64
    gradient_clip: float = 1.
    time_scale_years: float = 7.
    # Preserve the shared checkpoint schema. A0 never enables adaptive weighting.
    use_rhal: bool = False
    sample_alpha: float = .5
    risk_rho: float = 1.
    sample_lower: float = .5
    sample_upper: float = 2.
    task_lower: float = .25
    task_upper: float = 2.
    temperature: float = 2.
    ema_decay: float = .9
    warmup_epochs: int = 2
    dwa_ratio_lower: float = .2
    dwa_ratio_upper: float = 5.


def short_name(name):
    return str(name).split('__', 1)[-1]


@dataclass
class FeatureLayout:
    feature_names: list[str]
    grade_name: str
    grade_index: int
    year_index: int
    numeric_decode: dict[str, dict[str, float | int]]
    missing_indicators: dict[int, dict[str, float | int]]
    change_indices: list[int]

    @classmethod
    def from_preprocessor(cls, processor):
        names = [str(v) for v in processor.get_feature_names_out()]
        reduced = [short_name(v) for v in names]
        numeric_columns = list(next(cols for name, _, cols in processor.transformers_ if name == 'num'))
        numeric = processor.named_transformers_['num']
        numerical_names = list(numeric.get_feature_names_out(numeric_columns))
        scaler = numeric.named_steps['scaler']
        decode = {}
        for j, name in enumerate(numerical_names):
            matches = [i for i, n in enumerate(reduced) if n == str(name)]
            if len(matches) != 1:
                raise ValueError(f'Numeric feature name not unique: {name}')
            decode[str(name)] = {'index': matches[0], 'mean': float(scaler.mean_[j]),
                                 'scale': float(scaler.scale_[j])}
        grade = next((g for g in ('safe_grade', 'History Condition', 'Tunnel Condition') if g in decode), None)
        if grade is None or 'Data Year' not in decode:
            raise ValueError('Historical grade and Data Year must remain encoded numeric values.')
        indicator_map = {}
        for name, spec in decode.items():
            if name.startswith('missingindicator_'):
                value_name = name[len('missingindicator_'):]
                if value_name in decode:
                    indicator_map[int(decode[value_name]['index'])] = spec
        excluded = {'Data Year', 'Year Built', grade, 'History Grade Missing'}
        change_indices = [int(spec['index']) for name, spec in decode.items()
                          if name not in excluded and not name.startswith('missingindicator_')]
        # Historical rehabilitation one-hot changes are allowed known descriptors.
        change_indices += [i for i, name in enumerate(reduced)
                           if name.startswith('Rehabilitated_') and i not in change_indices]
        return cls(names, grade, int(decode[grade]['index']), int(decode['Data Year']['index']),
                   decode, indicator_map, change_indices)


def decode_column(x, spec):
    return x[..., int(spec['index'])].astype(np.float64)*float(spec['scale'])+float(spec['mean'])


def prepare_history(x, padding_mask, layout: FeatureLayout, *, observed_mask=None,
                    grade_observed=None, strict_s1=False, time_scale_years=7.):
    """Derive risk/previous grades only from permitted historical predictors.

    strict_s1 requires an explicit pre-imputation historical grade mask. A fitted
    imputer may not emit a missing indicator for missingness absent in its anchor.
    No y/outcome parameter exists in this function.
    """
    x = np.asarray(x, dtype=np.float32)
    pad = np.asarray(padding_mask, dtype=bool)
    if x.ndim != 3 or pad.shape != x.shape[:2] or x.shape[-1] != len(layout.feature_names):
        raise ValueError('Bad prepared arrays / feature layout.')
    if not np.isfinite(x).all() or pad.all(1).any():
        raise ValueError('Finite inputs and at least one non-padding historical token required.')
    if strict_s1 and grade_observed is None:
        raise ValueError('strict_s1 requires grade_observed from raw historical rows, not imputed guesses.')
    observed = np.broadcast_to((~pad)[...,None], x.shape).copy()
    if observed_mask is not None:
        if np.asarray(observed_mask).shape != x.shape:
            raise ValueError('observed_mask must match x.')
        observed &= np.asarray(observed_mask, dtype=bool)
        if np.any((~pad) & ~observed[...,layout.year_index]):
            raise ValueError('Use a full observation mask, not a noise-only feature eligibility mask; Data Year must be observed.')
    for value_index, spec in layout.missing_indicators.items():
        observed[..., value_index] &= decode_column(x, spec) < .5
    if grade_observed is not None:
        if np.asarray(grade_observed).shape != pad.shape:
            raise ValueError('grade_observed must have shape[N,L].')
        observed[..., layout.grade_index] &= np.asarray(grade_observed, dtype=bool)
    raw_grade = decode_column(x, layout.numeric_decode[layout.grade_name])
    known_grade = observed[..., layout.grade_index]
    if np.any(known_grade & ((np.abs(raw_grade-np.rint(raw_grade)) > .002) | (raw_grade < .998) | (raw_grade > 4.002))):
        raise ValueError('Observed historical grades do not decode to integers1..4. Supply a correct missing-grade mask.')
    grades = np.where(known_grade, np.rint(raw_grade), 0).astype(np.int64)
    raw_year = decode_column(x, layout.numeric_decode['Data Year'])
    if np.any((~pad) & (np.abs(raw_year-np.rint(raw_year)) > .02)):
        raise ValueError('Calendar years failed inverse transform.')
    years = np.where(~pad, np.rint(raw_year), 0).astype(np.int64)
    previous = np.zeros(len(x), dtype=np.int64)
    risk = np.zeros(len(x), dtype=np.float64)
    risk_missing = np.ones(len(x), dtype=bool)
    endpoint = np.zeros((len(x),3), dtype=np.float32)
    for i in range(len(x)):
        valid_positions = np.flatnonzero(~pad[i])
        if np.any(np.diff(years[i, valid_positions]) <= 0):
            raise ValueError('Historical years must be strictly increasing.')
        valid_grades = np.flatnonzero(known_grade[i])
        if len(valid_grades):
            previous[i] = grades[i,valid_grades[-1]]
            run = 1
            for a,b in zip(valid_grades[-2::-1],valid_grades[:0:-1]):
                if years[i,b]-years[i,a] != 1 or grades[i,a] != previous[i]:
                    break
                run += 1
            endpoint[i,1] = run/float(time_scale_years)
            endpoint[i,2] = 1.
        pair_ok = known_grade[i,1:] & known_grade[i,:-1] & (np.diff(years[i]) == 1)
        if pair_ok.any():
            changes = np.diff(grades[i])
            risk[i] = float((changes[pair_ok] != 0).mean())
            risk_missing[i] = False
            endpoint[i,0] = changes[np.flatnonzero(pair_ok)[-1]]/3.
    relative_time = (years - np.max(np.where(~pad, years, -100000),axis=1,keepdims=True))/float(time_scale_years)
    relative_time[pad] = 0
    return {'x': x.copy(), 'padding': pad.copy(), 'observed': observed,
            'grades': grades, 'grade_known': known_grade, 'years': years,
            'relative_time': relative_time.astype(np.float32), 'previous_grade': previous,
            'risk': risk, 'risk_missing': risk_missing, 'endpoint': endpoint}


class MaskedAttentionPool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(d,d//2),nn.Tanh(),nn.Linear(d//2,1))

    def forward(self, values, padding):
        score = self.score(values).squeeze(-1).masked_fill(padding, -1e9)
        weight = torch.softmax(score,dim=1)
        return (weight.unsqueeze(-1)*values).sum(1)


class TVT(nn.Module):
    """Both branches attend to historical observations only."""
    def __init__(self, layout: FeatureLayout, config: TVTConfig):
        super().__init__()
        self.config = config
        self.layout = layout
        d, features = config.d_model, len(layout.feature_names)
        self.observation_embed = nn.Sequential(nn.Linear(3,d),nn.GELU(),nn.Linear(d,d))
        self.variable_identity = nn.Parameter(torch.empty(1,features,d))
        self.variable_cls = nn.Parameter(torch.zeros(1,1,d))
        nn.init.normal_(self.variable_identity,std=.02)
        encoder = lambda: nn.TransformerEncoder(nn.TransformerEncoderLayer(
            d_model=d,nhead=config.heads,dim_feedforward=config.ff_dim,
            dropout=config.dropout,activation='gelu',batch_first=True,norm_first=True),
            num_layers=config.layers)
        self.variable_encoder = encoder()
        self.variable_pool = MaskedAttentionPool(d)
        self.change_embed = nn.Sequential(nn.Linear(2*len(layout.change_indices)+4,d),nn.LayerNorm(d),nn.GELU())
        self.change_cls = nn.Parameter(torch.zeros(1,1,d))
        self.change_encoder = encoder()
        self.change_pool = MaskedAttentionPool(d)
        self.change_summary = nn.Sequential(nn.Linear(d+3,d),nn.LayerNorm(d),nn.GELU())
        self.static_encoder = nn.Sequential(nn.Linear(2*features,d),nn.LayerNorm(d),nn.GELU())
        self.fusion = nn.Sequential(nn.Linear(3*d,d),nn.LayerNorm(d),nn.GELU(),nn.Dropout(config.dropout))
        self.grade_head = nn.Linear(d,4)
        self.direction_head = nn.Linear(d,3)

    def forward(self, x, padding, observed, grades, grade_known, years, relative_time, endpoint):
        valid = ~padding
        observed = observed & valid.unsqueeze(-1)
        clean = torch.where(observed,x,torch.zeros_like(x))
        # Shared temporal mapping has no learned absolute position left unseen at forecast.
        obs_input = torch.stack([clean, observed.to(x.dtype),
                                relative_time.unsqueeze(-1).expand_as(x)],dim=-1)
        embedded = self.observation_embed(obs_input)
        token = (embedded*valid[:,:,None,None]).sum(1)/valid.sum(1)[:,None,None]
        token = token+self.variable_identity
        observed_n = observed.sum(1)
        min_value = clean.masked_fill(~observed,float('inf')).amin(1)
        max_value = clean.masked_fill(~observed,float('-inf')).amax(1)
        status_constant = (observed_n == 0) | (observed_n == valid.sum(1)[:,None])
        constant = (observed_n > 0) & status_constant & ((max_value-min_value).abs() <= 1e-6)
        var_mask = torch.cat([torch.zeros((len(x),1),dtype=torch.bool,device=x.device),constant],1)
        var_values = torch.cat([self.variable_cls.expand(len(x),-1,-1),token],1)
        hv = self.variable_pool(self.variable_encoder(var_values,src_key_padding_mask=var_mask),var_mask)
        # The context contains only features constant inside each observed history.
        last_position = torch.where(valid,torch.arange(x.shape[1],device=x.device),-1).amax(1)
        last = clean[torch.arange(len(x),device=x.device),last_position]
        static = self.static_encoder(torch.cat([last*constant,constant.to(x.dtype)],dim=1))
        if x.shape[1] > 1:
            pair = valid[:,1:] & valid[:,:-1] & (years[:,1:] > years[:,:-1])
            indices = self.layout.change_indices
            known_pair = observed[:,1:,indices] & observed[:,:-1,indices] & pair.unsqueeze(-1)
            dx = torch.where(known_pair,clean[:,1:,indices]-clean[:,:-1,indices],0.)
            grade_pair = grade_known[:,1:] & grade_known[:,:-1] & pair
            dg = torch.where(grade_pair,(grades[:,1:]-grades[:,:-1]).to(x.dtype)/3.,0.)
            dt = torch.where(pair,(years[:,1:]-years[:,:-1]).to(x.dtype)/self.config.time_scale_years,0.)
            change_input = torch.cat([dx,known_pair.to(x.dtype),dg.unsqueeze(-1),
                                      grade_pair.to(x.dtype).unsqueeze(-1),dt.unsqueeze(-1),
                                      relative_time[:,1:].unsqueeze(-1)],dim=-1)
            change_mask = ~pair
        else:
            change_input = x.new_zeros((len(x),1,2*len(self.layout.change_indices)+4))
            change_mask = torch.ones((len(x),1),dtype=torch.bool,device=x.device)
        h_change = self.change_embed(change_input)
        h_change = torch.cat([self.change_cls.expand(len(x),-1,-1),h_change],1)
        change_mask = torch.cat([torch.zeros((len(x),1),dtype=torch.bool,device=x.device),change_mask],1)
        h_change = self.change_pool(self.change_encoder(h_change,src_key_padding_mask=change_mask),change_mask)
        h_change = self.change_summary(torch.cat([h_change,endpoint],1))
        z = self.fusion(torch.cat([hv,h_change,static],1))
        return self.grade_head(z), self.direction_head(z)


PACK_KEYS = ('x','padding','observed','grades','grade_known','years','relative_time','endpoint')


def derived_directions(grade_probabilities, previous_grade):
    c = previous_grade.to(torch.long)
    grade = torch.arange(1,5,device=c.device)[None,:]
    p = grade_probabilities
    result = torch.stack([(p*(grade<c[:,None])).sum(1),
                          (p*(grade==c[:,None])).sum(1),
                          (p*(grade>c[:,None])).sum(1)],dim=1)
    valid = (c >= 1) & (c <= 4)
    return result*valid[:,None], valid


def component_losses(grade_logits, direction_logits, y0, previous_grade, beta=.25):
    p = torch.softmax(grade_logits,dim=1)
    thresholds = torch.arange(3,device=y0.device)[None,:]
    observed_cdf = (y0[:,None] <= thresholds).to(p.dtype)
    ordinal = (p.cumsum(1)[:,:3]-observed_cdf).square().sum(1)
    grade_loss = F.cross_entropy(grade_logits,y0,reduction='none')+beta*ordinal
    pi, known = derived_directions(p,previous_grade)
    new_grade = y0+1
    target_direction = torch.where(new_grade < previous_grade,0,torch.where(new_grade == previous_grade,1,2))
    direction_loss = F.cross_entropy(direction_logits,target_direction,reduction='none')*known
    q = torch.softmax(direction_logits,dim=1)
    midpoint = .5*(q+pi)
    kl = lambda a: torch.where(a>0,a*(a.clamp_min(1e-8).log()-midpoint.clamp_min(1e-8).log()),0.).sum(1)
    consistency = .5*(kl(q)+kl(pi))*known
    return torch.stack([grade_loss,direction_loss,consistency],dim=1)


def load_layout(path: str | Path) -> FeatureLayout:
    layout = json.loads(Path(path).read_text(encoding="utf-8-sig"))["layout"]
    layout["missing_indicators"] = {int(key): value for key, value in layout["missing_indicators"].items()}
    return FeatureLayout(**layout)
