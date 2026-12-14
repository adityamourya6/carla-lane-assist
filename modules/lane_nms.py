import torch

def nms(proposals, scores, overlap=50, top_k=4):
    if scores.numel() == 0:
        return torch.zeros(0, dtype=torch.long), 0, scores
    order = scores.argsort(descending=True)
    xs_all = proposals[:, 5:]
    keep = []
    for idx in order:
        i = idx.item()
        duplicate = False
        for j in keep:
            valid = (xs_all[i] > 0) & (xs_all[j] > 0)
            if valid.sum() > 0:
                diff = (xs_all[i][valid] - xs_all[j][valid]).abs().mean().item()
                if diff < overlap:
                    duplicate = True
                    break
        if not duplicate:
            keep.append(i)
        if len(keep) >= top_k:
            break
    keep_t = torch.tensor(keep, dtype=torch.long, device=scores.device)
    return keep_t, len(keep_t), scores[keep_t]
