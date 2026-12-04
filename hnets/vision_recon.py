"""Pure-PyTorch FP32 image reconstruction objectives and PSNR/SSIM metrics."""
import math
from numbers import Real
import torch
import torch.nn.functional as F


def _pair(pred, target):
    if pred.ndim != 4 or pred.shape != target.shape or any(n < 1 for n in pred.shape):
        raise ValueError('matching nonempty [B,C,H,W] images required')
    if not pred.is_floating_point() or not target.is_floating_point() or pred.device != target.device:
        raise ValueError('floating images on the same device required')
    return pred.float(), target.float()


def _positive(value, name):
    if isinstance(value,bool) or not isinstance(value,Real) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be finite and positive')


def _charbonnier(pred, target, eps):
    return ((pred-target).square() + eps*eps).sqrt().mean()


def _edge(pred, target):
    loss = pred.sum() * 0
    if pred.size(-1) > 1:
        loss = loss + ((pred[...,1:]-pred[...,:-1]) - (target[...,1:]-target[...,:-1])).abs().mean()
    if pred.size(-2) > 1:
        loss = loss + ((pred[...,1:,:]-pred[...,:-1,:]) - (target[...,1:,:]-target[...,:-1,:])).abs().mean()
    return loss


def _fft(pred, target):
    return (torch.fft.rfft2(pred).abs().log1p()-torch.fft.rfft2(target).abs().log1p()).abs().mean()


def charbonnier_loss(pred, target, eps=1e-3):
    _positive(eps,'eps')
    with torch.autocast(device_type=pred.device.type,enabled=False):
        p,t = _pair(pred,target); return _charbonnier(p,t,eps)


def edge_gradient_loss(pred, target):
    """Sum of horizontal and vertical mean absolute gradient differences."""
    with torch.autocast(device_type=pred.device.type,enabled=False):
        p,t = _pair(pred,target); return _edge(p,t)


def fft_amplitude_loss(pred, target):
    """Mean L1 log1p amplitude difference; PyTorch's default FFT normalization."""
    with torch.autocast(device_type=pred.device.type,enabled=False):
        p,t = _pair(pred,target); return _fft(p,t)


def vision_recon_loss(pred, target, *, l1_weight=1., edge_weight=.2, fft_weight=.05):
    weights = (l1_weight,edge_weight,fft_weight)
    if any(isinstance(v,bool) or not isinstance(v,Real) or not math.isfinite(v) or v < 0 for v in weights):
        raise ValueError('loss weights must be finite and nonnegative')
    with torch.autocast(device_type=pred.device.type,enabled=False):
        p,t = _pair(pred,target)
        char,edge,fft = _charbonnier(p,t,1e-3),_edge(p,t),_fft(p,t)
        total = l1_weight*char + edge_weight*edge + fft_weight*fft
    return total, dict(charbonnier=char.detach().item(),edge=edge.detach().item(),fft=fft.detach().item(),total=total.detach().item())


@torch.no_grad()
def compute_psnr(pred, target, *, data_range=1., eps=1e-8):
    _positive(data_range,'data_range');_positive(eps,'eps')
    with torch.autocast(device_type=pred.device.type,enabled=False):
        p,t = _pair(pred,target); mse = (p-t).square().mean().clamp_min(eps)
        result = (10*torch.log10(data_range*data_range/mse)).item()
    if not math.isfinite(result): raise ValueError('nonfinite PSNR; check image values/range')
    return result


@torch.no_grad()
def compute_ssim(pred, target, *, data_range=1., window_size=7):
    """Gaussian sigma=1.5, valid windows; shrink odd window for tiny images."""
    _positive(data_range,'data_range')
    if type(window_size) is not int or window_size < 1 or window_size % 2 != 1:
        raise ValueError('window_size must be a positive odd integer')
    with torch.autocast(device_type=pred.device.type,enabled=False):
        p,t = _pair(pred,target)
        ws = min(window_size,p.size(-2),p.size(-1)); ws -= 1-ws%2
        axis = torch.arange(ws,device=p.device,dtype=torch.float32)-(ws-1)/2
        g = (-axis.square()/(2*1.5**2)).exp();g = g/g.sum()
        kernel = (g[:,None]*g[None,:])[None,None].expand(p.size(1),1,ws,ws).contiguous()
        def conv(x):return F.conv2d(x,kernel,groups=p.size(1))
        mu_p,mu_t = conv(p),conv(t)
        var_p,var_t = conv(p.square())-mu_p.square(),conv(t.square())-mu_t.square()
        cov = conv(p*t)-mu_p*mu_t
        c1,c2 = (.01*data_range)**2,(.03*data_range)**2
        result = (((2*mu_p*mu_t+c1)*(2*cov+c2))/((mu_p.square()+mu_t.square()+c1)*(var_p+var_t+c2))).mean().clamp(-1,1).item()
    if not math.isfinite(result): raise ValueError('nonfinite SSIM; check image values/range')
    return result


def group_boundary_mask(group_ids, grid_hw):
    """Both sides of non-cyclic 4-neighbor group boundaries, [B,1,H,W]."""
    if not isinstance(grid_hw, (tuple, list)) or len(grid_hw) != 2 or any(type(v) is not int or v < 1 for v in grid_hw):
        raise ValueError('grid_hw requires two positive integers')
    h,w = grid_hw
    if group_ids.ndim != 2 or group_ids.size(0) < 1 or group_ids.size(1) != h*w or group_ids.dtype not in (torch.uint8,torch.int8,torch.int16,torch.int32,torch.int64):
        raise ValueError('group_ids must be integer [B,H*W]')
    grid = group_ids.reshape(group_ids.size(0),h,w)
    mask = torch.zeros_like(grid,dtype=torch.bool)
    dx = grid[:,:,1:] != grid[:,:,:-1]
    dy = grid[:,1:,:] != grid[:,:-1,:]
    mask[:,:,1:] |= dx; mask[:,:,:-1] |= dx
    mask[:,1:,:] |= dy; mask[:,:-1,:] |= dy
    return mask[:,None]
