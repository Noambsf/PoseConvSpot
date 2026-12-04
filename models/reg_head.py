import torch
import torch.nn as nn
    
class WeightedMSELoss(nn.Module):
    def __init__(self, positive_weight=10.0):
        super(WeightedMSELoss, self).__init__()
        self.positive_weight = positive_weight

    def forward(self, pred, target):
        se = (pred - target) ** 2
        
        # Weights mask
        weights = torch.ones_like(target)
        weights[target > 0.001] = self.positive_weight
        
        return torch.mean(weights * se)

class SoftIOULoss(nn.Module):
    def __init__(self, epsilon=1e-6) :
        super(SoftIOULoss, self).__init__()
        self.epsilon = epsilon
        
    def forward(self, pred, target) :
        # Shape (B, T, num_classes)
        intersection = torch.sum(pred*target, dim=1)
        union = torch.sum(pred + target - (pred*target), dim=1)

        iou = (intersection + self.epsilon) / (union + self.epsilon)

        return 1 - iou.mean()
    
class HybridLoss(nn.Module) :
    def __init__(self, alpha=1.0, beta=0.0, positive_weight=10.0) :
        super(HybridLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.positive_weight = positive_weight

    def forward(self, pred, target) :
        mse = WeightedMSELoss(self.positive_weight)
        soft_tiou = SoftIOULoss()
        return self.alpha*mse(pred, target) + self.beta*soft_tiou(pred, target)
    
class SoftFocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.25):
        super(SoftFocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, pred, target):
        
        # Stabilize the predictions to avoid log(0) issues
        pred = torch.clamp(pred, min=1e-5, max=1.0-1e-5)
        
        # Standard BCE
        bce = - (target * torch.log(pred) + (1.0 - target) * torch.log(1.0 - pred))
        
        # Focal weighting
        focal_weight = torch.abs(target - pred) ** self.gamma
        
        # Class imbalance weighting
        alpha_weight = target * self.alpha + (1.0 - target) * (1.0 - self.alpha)
        
        loss = alpha_weight * focal_weight * bce
        
        return loss.mean()

# class HybridLossFocal(nn.Module) :
    
#     def __init__(self, alpha_focal=1.0, beta_iou=1.0, gamma=2.0) :
#         super(HybridLossFocal, self).__init__()
#         self.alpha_focal = alpha_focal
#         self.beta_iou = beta_iou
        
#         self.focal = SoftFocalLoss(gamma=gamma, alpha=0.25)
#         self.soft_tiou = SoftIOULoss()

#     def forward(self, pred, target) :

#         loss_focal = self.focal(pred, target)
#         loss_iou = self.soft_tiou(pred, target)
        
#         return self.alpha_focal * loss_focal + self.beta_iou * loss_iou


    
class StripPool(nn.Module):
    """
    Encodes separately the vertical and horizontal information.
    """
    def __init__(self, channels):
        super().__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))  # Keep H, reduce W -> (C, H, 1)
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))  # Keep W, reduce H -> (C, 1, W)

        self.conv_h = nn.Conv2d(channels, channels // 2, kernel_size=1)
        self.conv_w = nn.Conv2d(channels, channels // 2, kernel_size=1)
        self.fuse   = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x):
        # x : (B*T, C, H, W)
        h_feat = self.pool_h(x)                    # (B*T, C, H, 1)
        w_feat = self.pool_w(x)                    # (B*T, C, 1, W)

        h_feat = self.conv_h(h_feat)               # (B*T, C//2, H, 1)
        w_feat = self.conv_w(w_feat)               # (B*T, C//2, 1, W)

        # Broadcast et combinaison
        combined = torch.cat([
            h_feat.expand(-1, -1, -1, x.shape[-1]),   # (B*T, C//2, H, W)
            w_feat.expand(-1, -1, x.shape[-2], -1)    # (B*T, C//2, H, W)
        ], dim=1)                                      # (B*T, C, H, W)

        return self.fuse(combined + x).mean(dim=(-2, -1))  # (B*T, C)

class UnifiedJumpRegressor_SharedHead(nn.Module):
    def __init__(self, backbone, in_channels=512, dropout_ratio=0.4, num_layers=1):
        super().__init__()
        self.backbone = backbone
        self.strip_pool = StripPool(in_channels)

        self.temporal_conv = nn.Sequential(
            nn.Conv1d(in_channels, 256, kernel_size=5, padding=2),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Conv1d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
        )

        # A single shared GRU
        self.shared_gru = nn.GRU(
            input_size=256,
            hidden_size=128,
            num_layers=num_layers,
            batch_first=True
        )

        self.unmerged_head = nn.Sequential(
            nn.Dropout(dropout_ratio),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2),  # 2 classes (Index 0: Jump, Index 1: Landing)
            nn.Sigmoid()
        )

    def forward(self, x):
        feat = self.backbone(x)
        B, C, T, H, W = feat.shape

        feat_2d = feat.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        feat_pooled = self.strip_pool(feat_2d).reshape(B, T, C)

        x = feat_pooled.transpose(1, 2)
        x = self.temporal_conv(x)
        x = x.transpose(1, 2)                          # (B, T, 256)

        gru_out, _ = self.shared_gru(x)                # (B, T, 128)
        output_scores = self.unmerged_head(gru_out)    # (B, T, 2)

        return output_scores
    
class JumpRegressorCausal(nn.Module):
    def __init__(self, backbone, in_channels=512, dropout_ratio=0.4, num_layers=1):
        super().__init__()
        self.backbone = backbone
        self.strip_pool = StripPool(in_channels)

        self.temporal_conv = nn.Sequential(
            nn.Conv1d(in_channels, 256, kernel_size=5, padding=2),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Conv1d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
        )

        self.jump_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(dropout_ratio),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

        # Input : features (256) + predicted jump score (1) = 257
        self.landing_gru = nn.GRU(
            input_size=256 + 1,
            hidden_size=128,
            num_layers= num_layers,
            batch_first=True
        )

        self.landing_head = nn.Sequential(
            nn.Dropout(dropout_ratio),
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        feat = self.backbone(x)
        B, C, T, H, W = feat.shape

        feat_2d = feat.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        feat_pooled = self.strip_pool(feat_2d).reshape(B, T, C)

        x = feat_pooled.transpose(1, 2)
        x = self.temporal_conv(x)
        x = x.transpose(1, 2)                    # (B, T, 256)

        # Jump prediction
        jump_scores = self.jump_head(x)           # (B, T, 1)

        # Landing conditioned on jump scores
        landing_input = torch.cat([x, jump_scores.detach()], dim=-1)  # (B, T, 257)
        gru_out, _ = self.landing_gru(landing_input)                   # (B, T, 128)
        landing_scores = self.landing_head(gru_out)                    # (B, T, 1)

        return torch.cat([jump_scores, landing_scores], dim=-1)        # (B, T, 2)
    
