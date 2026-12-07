"""Aspect-preserving shared image/content/canvas geometry (no actuator units).

Coordinates are continuous pixel-edge coordinates: source [0,W]x[0,H],
canvas [0,CW]x[0,CH]. UV uses these same extents, not pixel-center W-1.
Action cursor/motion physical client coordinates are never implicitly converted.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class LetterboxTransform:
    source_hw: tuple
    resized_hw: tuple
    canvas_hw: tuple
    pad_ltrb: tuple

    @classmethod
    def from_source(cls, source_hw, canvas_hw=(448, 768)):
        if len(source_hw) != 2 or len(canvas_hw) != 2 or any(type(v) is not int or v <= 0 for v in (*source_hw, *canvas_hw)):
            raise ValueError('positive integer source/canvas dimensions required')
        h, w = source_hw; ch, cw = canvas_hw
        scale = min(cw / w, ch / h)
        rh, rw = max(1, round(h * scale)), max(1, round(w * scale))
        # Canonical longside768 transform; alignment padding is distinct from resize.
        if canvas_hw == (448, 768) and w * 9 == h * 16:
            rh, rw = 432, 768
        left, top = (cw-rw)//2, (ch-rh)//2
        return cls(tuple(source_hw), (rh, rw), tuple(canvas_hw), (left, top, cw-rw-left, ch-rh-top))

    @property
    def content_bounds(self):
        l,t,r,b=self.pad_ltrb; h,w=self.canvas_hw
        return (l,t,w-r,h-b)

    @property
    def content_uv_bounds(self):
        l,t,r,b=self.content_bounds; h,w=self.canvas_hw
        return (l/w,t/h,r/w,b/h)

    def source_to_canvas(self, x, y):
        sh,sw=self.source_hw; rh,rw=self.resized_hw; l,t,_,_=self.pad_ltrb
        return (x*rw/sw+l, y*rh/sh+t)

    def canvas_to_source(self, x, y):
        sh,sw=self.source_hw; rh,rw=self.resized_hw; l,t,_,_=self.pad_ltrb
        return ((x-l)*sw/rw, (y-t)*sh/rh)

    def source_uv_to_canvas_uv(self, u, v):
        sh,sw=self.source_hw; ch,cw=self.canvas_hw
        x,y=self.source_to_canvas(u*sw,v*sh)
        return x/cw,y/ch

    def canvas_uv_to_source_uv(self, u, v):
        sh,sw=self.source_hw; ch,cw=self.canvas_hw
        x,y=self.canvas_to_source(u*cw,v*ch)
        return x/sw,y/sh

    def apply(self, images):
        """[B,C,T,H,W] float tensor; fixed bilinear resize then zero letterbox."""
        import torch.nn.functional as F
        if images.ndim!=5 or tuple(images.shape[-2:])!=self.source_hw:
            raise ValueError('temporal clip must match declared source geometry')
        b,c,t,h,w=images.shape
        frames=images.permute(0,2,1,3,4).reshape(b*t,c,h,w)
        if self.resized_hw!=self.source_hw:
            frames=F.interpolate(frames,size=self.resized_hw,mode='bilinear',align_corners=False,antialias=True)
        l,top,r,bottom=self.pad_ltrb
        frames=F.pad(frames,(l,r,top,bottom),value=0.)
        ch,cw=self.canvas_hw
        return frames.reshape(b,t,c,ch,cw).permute(0,2,1,3,4).contiguous()
