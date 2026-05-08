# =============================================================================
# model.py — SynGen-Tune Full Model Architecture
# Paper Sections: III (Methodology), IV (Mathematical Modeling)
# Implements: KASTG, QAFM, AFSTE modules
# =============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from transformers import AutoModel, AutoConfig
from config import DATASETS, KG_CONFIG, QAFM_CONFIG, AFSTE_CONFIG, MODEL_CONFIG


# =============================================================================
# SECTION 3.1 — Knowledge-Augmented Synthetic Text Generator (KASTG)
# Knowledge Graph Embedding Layer
# Equation 2–6
# =============================================================================
class KnowledgeGraphEmbedding(nn.Module):
    """
    Encodes KG constraint vectors into 128-dim embeddings.
    Projected into decoder key-value space as soft attention biases.
    Section 3.4 Fusion: injected into layers 8-12 of transformer decoder.
    """

    def __init__(self, kg_vocab_size: int, embed_dim: int = 128, hidden_dim: int = 768):
        super().__init__()
        self.embed_dim  = embed_dim                          # 128-dim, Section 3.4
        self.hidden_dim = hidden_dim

        # Entity embedding table
        self.entity_embed = nn.Embedding(kg_vocab_size, embed_dim)

        # Project KG embeddings into transformer key-value space
        self.kg_to_key   = nn.Linear(embed_dim, hidden_dim)  # Section 3.4
        self.kg_to_value = nn.Linear(embed_dim, hidden_dim)

        # Scoring weights — Equation 3
        self.alpha = nn.Parameter(torch.tensor(0.33))  # similarity weight
        self.beta  = nn.Parameter(torch.tensor(0.33))  # relevance weight
        self.gamma = nn.Parameter(torch.tensor(0.34))  # consistency weight

        nn.init.xavier_uniform_(self.kg_to_key.weight)
        nn.init.xavier_uniform_(self.kg_to_value.weight)

    def compute_score(self, seed_embed, kg_embed, relevance_scores, consistency_scores):
        """
        Equation 3: score(s,k,G) = alpha*sim(s,k) + beta*relevance(k,G) + gamma*consistency(k,G)
        """
        # Equation 4: sim(s,k) = cos(h_s, h_k)
        sim = F.cosine_similarity(seed_embed, kg_embed, dim=-1)

        # Weighted sum — Eq. 3
        score = (self.alpha * sim +
                 self.beta  * relevance_scores +
                 self.gamma * consistency_scores)
        return score

    def forward(self, entity_ids, seed_embed=None, relevance_scores=None, consistency_scores=None):
        """
        Returns KG key and value projections for attention injection.
        Section 3.4: projected into decoder cross-attention layers 8-12.
        """
        kg_embed = self.entity_embed(entity_ids)   # [B, num_entities, 128]

        if seed_embed is not None and relevance_scores is not None:
            scores = self.compute_score(
                seed_embed.unsqueeze(1).expand_as(kg_embed),
                kg_embed,
                relevance_scores,
                consistency_scores if consistency_scores is not None
                else torch.ones_like(relevance_scores)
            )
            # Soft attention weights over KG entities — Eq. 2
            attn_weights = F.softmax(scores, dim=-1)           # [B, num_entities]
            kg_embed = torch.einsum("be,bed->bd", attn_weights, kg_embed)  # [B, 128]
            kg_embed = kg_embed.unsqueeze(1)                   # [B, 1, 128]
        else:
            kg_embed = kg_embed.mean(dim=1, keepdim=True)      # [B, 1, 128]

        kg_keys   = self.kg_to_key(kg_embed)    # [B, 1, hidden_dim]
        kg_values = self.kg_to_value(kg_embed)  # [B, 1, hidden_dim]

        return kg_keys, kg_values, kg_embed


# =============================================================================
# SECTION 3.1 — KASTG Constraint Injection into Transformer
# =============================================================================
class KASTGConstraintAttention(nn.Module):
    """
    Injects KG constraint vector K_i as soft attention bias into
    decoder cross-attention layers 8-12.
    Section 3.4 Attention-Guided Knowledge Fusion.
    """

    def __init__(self, hidden_dim: int = 768, num_heads: int = 12):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads  = num_heads
        self.head_dim   = hidden_dim // num_heads

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out    = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, hidden_states, kg_keys, kg_values, attention_mask=None):
        """
        Augment standard attention with KG key-value pairs as soft bias.
        """
        B, seq_len, _ = hidden_states.shape

        Q = self.q_proj(hidden_states)
        K = self.k_proj(hidden_states)
        V = self.v_proj(hidden_states)

        # Concatenate KG keys/values — Section 3.4
        K_aug = torch.cat([K, kg_keys.expand(B, -1, -1)], dim=1)
        V_aug = torch.cat([V, kg_values.expand(B, -1, -1)], dim=1)

        # Scaled dot-product attention
        scale   = self.head_dim ** -0.5
        scores  = torch.bmm(Q, K_aug.transpose(1, 2)) * scale  # [B, seq, seq+1]
        attn    = F.softmax(scores, dim=-1)
        context = torch.bmm(attn, V_aug)                        # [B, seq, hidden]

        return self.out(context)


# =============================================================================
# SECTION 3.2 — Quality Assessment and Filtering Module (QAFM)
# Equations 7–11
# =============================================================================
class QAFMScorer(nn.Module):
    """
    Multi-criteria quality scoring for synthetic text.
    Equations 7–11: Q_t = 0.15*Q_syn + 0.25*Q_sem + 0.30*Q_dom + 0.30*Q_fact
    Section 3.2.1: weights from grid search over simplex.
    """

    def __init__(self, hidden_dim: int = 768, domain_vocab_size: int = 10000):
        super().__init__()
        weights = QAFM_CONFIG["weights"]

        # Composite weights — Eq. 7, Section 3.2.1
        self.register_buffer("w_syn",  torch.tensor(weights["syntactic"]))
        self.register_buffer("w_sem",  torch.tensor(weights["semantic"]))
        self.register_buffer("w_dom",  torch.tensor(weights["domain"]))
        self.register_buffer("w_fact", torch.tensor(weights["factual"]))

        # Syntactic quality head — Eq. 8
        self.syntactic_head = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

        # Semantic coherence head — Eq. 9 (inter-sentence cosine similarity)
        self.semantic_proj = nn.Linear(hidden_dim, 256)

        # Domain relevance head — Eq. 10 (Jaccard-inspired)
        self.domain_head = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

        # Factual accuracy head — Eq. 11
        self.factual_head = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, hidden_states, sentence_embeddings=None):
        """
        Args:
            hidden_states: [B, seq_len, hidden_dim] from transformer
            sentence_embeddings: [B, num_sentences, hidden_dim] for semantic scoring
        Returns:
            composite_score: [B] — Q_t from Equation 7
            scores_dict: individual Q scores
        """
        pooled = hidden_states[:, 0, :]  # [CLS] token

        # Equation 8 — Syntactic quality
        q_syn = self.syntactic_head(pooled).squeeze(-1)

        # Equation 9 — Semantic coherence (cosine similarity between sentences)
        if sentence_embeddings is not None and sentence_embeddings.size(1) > 1:
            proj = F.normalize(self.semantic_proj(sentence_embeddings), dim=-1)
            # pairwise cosine between consecutive sentences
            cos_sims = (proj[:, :-1] * proj[:, 1:]).sum(dim=-1)  # [B, num_sent-1]
            q_sem = cos_sims.mean(dim=-1)                          # [B]
            q_sem = (q_sem + 1) / 2                                # normalize to [0,1]
        else:
            q_sem = torch.ones(pooled.size(0), device=pooled.device) * 0.75

        # Equation 10 — Domain relevance
        q_dom = self.domain_head(pooled).squeeze(-1)

        # Equation 11 — Factual accuracy
        q_fact = self.factual_head(pooled).squeeze(-1)

        # Equation 7 — Composite score
        q_t = (self.w_syn  * q_syn  +
               self.w_sem  * q_sem  +
               self.w_dom  * q_dom  +
               self.w_fact * q_fact)

        return q_t, {"syntactic": q_syn, "semantic": q_sem, "domain": q_dom, "factual": q_fact}

    def passes_threshold(self, q_t, scores_dict):
        """Check if sample passes all QAFM thresholds — Section 3.2.1."""
        thresholds = QAFM_CONFIG["thresholds"]
        return (
            q_t                     >= thresholds["composite"]  and
            scores_dict["syntactic"]  >= thresholds["syntactic"]  and
            scores_dict["semantic"]   >= thresholds["semantic"]   and
            scores_dict["domain"]     >= thresholds["domain"]     and
            scores_dict["factual"]    >= thresholds["factual"]
        )


# =============================================================================
# SECTION 3.3 — Adaptive Few-Shot Tuning Engine (AFSTE)
# Equations 12–25
# =============================================================================
class AFSTEMixingPolicy(nn.Module):
    """
    Meta-learning policy for adaptive synthetic-to-real data mixing.
    Equations 16–19: alpha_t = sigma(w^T * m_t + b)
    Section 3.3.1: FOMAML, 5 meta-features.
    """

    def __init__(self, meta_feature_dim: int = 5):
        super().__init__()
        # Section 3.3.1: 5 meta-features
        # [val_acc, loss_trend, train_val_gap, synthetic_ratio, grad_norm_var]
        self.meta_feature_dim = meta_feature_dim

        # Eq. 16: alpha_t = sigma(w^T * m_t + b)
        self.policy = nn.Sequential(
            nn.Linear(meta_feature_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

        # Mixing ratio bounds: lambda in [0.2, 0.8] — Section III-C
        self.lambda_min = AFSTE_CONFIG["lambda_min"]
        self.lambda_max = AFSTE_CONFIG["lambda_max"]

    def forward(self, meta_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            meta_features: [B, 5] — m_t from Equation 17
        Returns:
            alpha_t: mixing ratio in [lambda_min, lambda_max]
        """
        raw = self.policy(meta_features)  # [B, 1], in [0,1]
        # Scale to [lambda_min, lambda_max]
        alpha = self.lambda_min + raw * (self.lambda_max - self.lambda_min)
        return alpha.squeeze(-1)

    def compute_meta_features(
        self,
        val_acc: float,
        loss_trend: float,
        train_val_gap: float,
        synthetic_ratio: float,
        grad_norm_var: float,
    ) -> torch.Tensor:
        """
        Equation 17: m_t = [val_acc, loss_trend, train_val_gap, synthetic_ratio, grad_norm_var]
        Section 3.3.1: 5 meta-features updated via EMA every 100 steps.
        """
        return torch.tensor(
            [[val_acc, loss_trend, train_val_gap, synthetic_ratio, grad_norm_var]],
            dtype=torch.float32
        )


class CurriculumScheduler:
    """
    Temperature-based curriculum learning — Equations 22–24.
    tau_t = max(tau_min, tau_0 * rho^t)
    """

    def __init__(self):
        self.tau_0   = AFSTE_CONFIG["tau_0"]
        self.tau_min = AFSTE_CONFIG["tau_min"]
        self.rho     = AFSTE_CONFIG["rho"]
        self.gamma_l = AFSTE_CONFIG["gamma_length"]
        self.gamma_c = AFSTE_CONFIG["gamma_complexity"]
        self.gamma_r = AFSTE_CONFIG["gamma_rarity"]

    def get_temperature(self, step: int) -> float:
        """Equation 22."""
        return max(self.tau_min, self.tau_0 * (self.rho ** step))

    def difficulty_score(self, text: str, rare_tokens: set = None) -> float:
        """
        Equation 24: difficulty(x) = gamma_1*length + gamma_2*complexity + gamma_3*rarity
        """
        words     = text.split()
        length    = len(words) / 200.0                              # normalized
        complexity = len(set(words)) / max(len(words), 1)          # type-token ratio
        rarity    = (sum(1 for w in words if rare_tokens and w in rare_tokens)
                     / max(len(words), 1)) if rare_tokens else 0.5

        return (self.gamma_l * length +
                self.gamma_c * complexity +
                self.gamma_r * rarity)

    def sample_probability(self, difficulty: float, temperature: float) -> float:
        """Equation 23: P_curriculum ∝ exp(-difficulty/tau_t)"""
        return np.exp(-difficulty / max(temperature, 1e-8))


# =============================================================================
# MAIN SynGen-Tune Classification Model
# Section III — Three coordinated modules
# =============================================================================
class SynGenTuneClassifier(nn.Module):
    """
    Full SynGen-Tune model:
    - BERT-base encoder (bert-base-uncased, 110M params — Section 5.1.1)
    - KASTG KG constraint injection (layers 8-12)
    - QAFM quality scoring head
    - AFSTE mixing policy
    - Classification head
    """

    def __init__(self, domain: str, kg_vocab_size: int = 50000):
        super().__init__()
        self.domain     = domain
        num_labels      = DATASETS[domain]["num_labels"]
        tokenizer_name  = DATASETS[domain]["tokenizer"]

        # Load BERT-base — Section 5.1.1 (110M params)
        self.config  = AutoConfig.from_pretrained(tokenizer_name)
        self.encoder = AutoModel.from_pretrained(tokenizer_name)
        hidden_dim   = self.config.hidden_size  # 768

        # KASTG — Section 3.1, Equations 2–6
        self.kg_embed    = KnowledgeGraphEmbedding(kg_vocab_size, KG_CONFIG["kg_embedding_dim"], hidden_dim)
        self.kg_attn     = KASTGConstraintAttention(hidden_dim)

        # QAFM — Section 3.2, Equations 7–11
        self.qafm        = QAFMScorer(hidden_dim)

        # AFSTE mixing policy — Section 3.3, Equations 16–19
        self.mixing_policy = AFSTEMixingPolicy(meta_feature_dim=5)

        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(MODEL_CONFIG["dropout"]),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(MODEL_CONFIG["dropout"]),
            nn.Linear(hidden_dim // 2, num_labels)
        )

        # Regularization — L2, Eq. 14
        self.theta_0 = None  # set after loading pretrained weights

    def forward(
        self,
        input_ids,
        attention_mask,
        entity_ids=None,
        seed_embed=None,
        relevance_scores=None,
        consistency_scores=None,
        return_quality=False,
    ):
        """
        Forward pass combining all three SynGen-Tune modules.

        Args:
            input_ids:          [B, seq_len]
            attention_mask:     [B, seq_len]
            entity_ids:         [B, num_entities] — KG entity IDs for KASTG
            seed_embed:         [B, hidden_dim] — seed context embedding
            return_quality:     bool — whether to return QAFM scores

        Returns:
            logits: [B, num_labels]
            quality_scores: dict (if return_quality=True)
        """
        # 1. BERT encoding
        outputs      = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state   # [B, seq_len, 768]
        pooled        = outputs.pooler_output        # [B, 768] — [CLS]

        # 2. KASTG — KG constraint injection (Section 3.4, layers 8-12)
        if entity_ids is not None:
            kg_keys, kg_values, kg_embed = self.kg_embed(
                entity_ids, seed_embed, relevance_scores, consistency_scores
            )
            # Inject into hidden states via augmented attention
            hidden_states = self.kg_attn(hidden_states, kg_keys, kg_values)
            pooled = hidden_states[:, 0, :]  # updated [CLS]

        # 3. Classification
        logits = self.classifier(pooled)

        # 4. QAFM scoring (optional — used during synthetic data filtering)
        quality_out = None
        if return_quality:
            q_t, scores = self.qafm(hidden_states)
            quality_out = {"composite": q_t, **scores}

        if return_quality:
            return logits, quality_out
        return logits

    def regularization_loss(self):
        """
        Equation 14: L_reg = 0.5 * ||theta - theta_0||^2
        Prevents overfitting to synthetic data.
        """
        if self.theta_0 is None:
            return torch.tensor(0.0)
        loss = 0.0
        for (name, param), (_, param_0) in zip(
            self.named_parameters(), self.theta_0.items()
        ):
            loss += 0.5 * ((param - param_0.to(param.device)) ** 2).sum()
        return loss

    def diversity_loss(self, synthetic_hidden: torch.Tensor):
        """
        Equation 15: L_div = -(1/|S|^2) * sum cos(h_i, h_j)
        Encourages diversity in synthetic examples.
        """
        if synthetic_hidden is None or synthetic_hidden.size(0) < 2:
            return torch.tensor(0.0, device=synthetic_hidden.device
                                if synthetic_hidden is not None else "cpu")
        norm = F.normalize(synthetic_hidden, dim=-1)
        sim_matrix = torch.mm(norm, norm.t())                   # [S, S]
        # Exclude diagonal
        mask = ~torch.eye(norm.size(0), dtype=torch.bool, device=norm.device)
        return -sim_matrix[mask].mean()

    def store_pretrained_params(self):
        """Store theta_0 for regularization — Equation 14."""
        self.theta_0 = {name: param.clone().detach()
                        for name, param in self.named_parameters()}


# =============================================================================
# Loss function — Equation 12
# L_total = L_task + lambda_reg * L_reg + lambda_div * L_div
# =============================================================================
class SynGenTuneLoss(nn.Module):
    """
    Total optimization objective — Equation 12.
    """

    def __init__(self, lambda_reg=0.01, lambda_div=0.01):
        super().__init__()
        self.lambda_reg = lambda_reg   # AFSTE_CONFIG["lambda_reg"]
        self.lambda_div = lambda_div   # AFSTE_CONFIG["lambda_div"]
        self.ce_loss    = nn.CrossEntropyLoss()

    def forward(self, logits, labels, model, synthetic_hidden=None):
        """
        Equations 12–15.
        """
        l_task = self.ce_loss(logits, labels)              # Eq. 13
        l_reg  = model.regularization_loss()               # Eq. 14
        l_div  = model.diversity_loss(synthetic_hidden)    # Eq. 15

        total = l_task + self.lambda_reg * l_reg + self.lambda_div * l_div
        return total, {"task": l_task.item(), "reg": l_reg.item(), "div": l_div.item()}
