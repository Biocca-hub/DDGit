import torch 

X = torch.load('../input/features.pt')
X_rev = X.clone()
X_rev[:, :960] *= -1          # delta: wt - mut = -(mut - wt)
X_aug = torch.cat([X, X_rev], dim=0)      # (2n, 1920)

torch.save(X, '../output/s4169_features.pt')
torch.save(X_rev, '../output/rev_s4169_features.pt')
torch.save(X_aug, '../output/s8338_features.pt')
