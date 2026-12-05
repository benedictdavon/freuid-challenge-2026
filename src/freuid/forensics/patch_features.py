from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor

from io import BytesIO
from pathlib import Path
from time import perf_counter
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn
from scipy.ndimage import gaussian_filter, laplace, median_filter, sobel

FAMILIES = {
    "highpass_noise": slice(0, 12),
    "jpeg_boundary": slice(12, 17),
    "dct_frequency": slice(17, 26),
    "recompression": slice(26, 41),
    "local_controls": slice(41, 55),
    "combined": slice(0, 55),
}
FEATURE_NAMES = (
    "hp_laplacian_abs_mean hp_laplacian_std hp_residual_abs_mean hp_residual_std "
    "hp_median_residual_mad hp_noise_variance hp_r_variance hp_g_variance hp_b_variance "
    "hp_rg_correlation hp_rb_correlation hp_gb_correlation "
    "jpeg_horizontal_boundary jpeg_vertical_boundary jpeg_boundary_ratio jpeg_boundary_variance jpeg_periodicity "
    "dct_dc_ratio dct_low_ratio dct_mid_ratio dct_high_ratio dct_high_low_ratio dct_entropy "
    "dct_hv_imbalance dct_diagonal_ratio dct_nearzero_high_ratio "
    "recomp75_mean recomp75_std recomp75_p95 recomp75_edge_weighted recomp75_block_ratio "
    "recomp90_mean recomp90_std recomp90_p95 recomp90_edge_weighted recomp90_block_ratio "
    "recomp_diff_mean recomp_diff_std recomp_diff_p95 recomp_diff_edge_weighted recomp_diff_block_ratio "
    "local_luma_mean local_luma_std local_saturation_mean local_saturation_std local_entropy "
    "local_gradient_mean local_gradient_std local_hv_balance local_edge_density local_orientation_entropy "
    "local_sharpness local_rg_correlation local_rb_correlation local_gb_correlation"
).split()
assert len(FEATURE_NAMES) == 55


def _finite(values: Iterable[float]) -> np.ndarray:
    out = np.asarray(list(values), dtype=np.float32)
    if out.shape != (len(out),) or not np.isfinite(out).all():
        raise ValueError("Forensic features contain NaN or infinity.")
    return out


def grid_boxes(width: int, height: int, grid: int = 8) -> list[tuple[int, int, int, int]]:
    if width < grid or height < grid:
        raise ValueError("Analysis image must be at least one pixel per grid cell.")
    xs = np.rint(np.linspace(0, width, grid + 1)).astype(int)
    ys = np.rint(np.linspace(0, height, grid + 1)).astype(int)
    boxes = [(xs[x], ys[y], xs[x + 1], ys[y + 1]) for y in range(grid) for x in range(grid)]
    if sum((r-l)*(b-t) for l,t,r,b in boxes) != width*height:
        raise RuntimeError("Grid does not cover the image exactly.")
    return boxes


def prepare_rgb(image: Image.Image, min_side: int = 64) -> np.ndarray:
    rgb = image.convert("RGB")
    w, h = rgb.size
    scale = max(1.0, min_side / max(1, w), min_side / max(1, h))
    if scale > 1.0:
        rgb = rgb.resize((max(min_side, round(w*scale)), max(min_side, round(h*scale))), Image.Resampling.BILINEAR)
    return np.asarray(rgb, dtype=np.uint8)


def recompress(rgb: np.ndarray, quality: int) -> np.ndarray:
    buffer = BytesIO()
    Image.fromarray(rgb, "RGB").save(buffer, "JPEG", quality=int(quality), subsampling=0, optimize=False, progressive=False)
    buffer.seek(0)
    with Image.open(buffer) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def _gray(rgb: np.ndarray) -> np.ndarray:
    x = rgb.astype(np.float32) / 255.0
    return 0.299*x[...,0] + 0.587*x[...,1] + 0.114*x[...,2]


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1).astype(float); b = b.reshape(-1).astype(float)
    if a.size < 2 or np.std(a) < 1e-10 or np.std(b) < 1e-10:
        return 0.0
    return float(np.clip(np.corrcoef(a, b)[0,1], -1.0, 1.0))


def block_boundary_features(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    dx = np.abs(np.diff(gray, axis=1)); dy = np.abs(np.diff(gray, axis=0))
    xb = np.arange(7, max(7, w-1), 8); yb = np.arange(7, max(7, h-1), 8)
    xv = dx[:, xb].reshape(-1) if xb.size else np.empty(0)
    yv = dy[yb, :].reshape(-1) if yb.size else np.empty(0)
    xm = np.ones(dx.shape[1], bool); ym = np.ones(dy.shape[0], bool)
    if xb.size: xm[xb] = False
    if yb.size: ym[yb] = False
    non = np.concatenate([dx[:,xm].reshape(-1), dy[ym,:].reshape(-1)])
    boundary = np.concatenate([xv,yv])
    bh = float(np.mean(yv)) if yv.size else 0.0
    bv = float(np.mean(xv)) if xv.size else 0.0
    bm = float(np.mean(boundary)) if boundary.size else 0.0
    nm = float(np.mean(non)) if non.size else 0.0
    ratio = bm/(nm+1e-8)
    return _finite([bh,bv,ratio,float(np.var(boundary)) if boundary.size else 0.0,(bm-nm)/(bm+nm+1e-8)])


def dct_features(gray: np.ndarray, size: int = 32) -> np.ndarray:
    small = np.asarray(Image.fromarray(np.clip(gray*255,0,255).astype(np.uint8)).resize((size,size), Image.Resampling.BILINEAR), np.float32)/255
    c = dctn(small, norm="ortho"); e = c*c; total=float(e.sum())+1e-12
    yy,xx=np.indices(e.shape); radius=np.sqrt(xx*xx+yy*yy)/np.sqrt(2*(size-1)**2)
    dc=float(e[0,0]/total); low=float(e[(radius>0)&(radius<=.25)].sum()/total)
    mid=float(e[(radius>.25)&(radius<=.5)].sum()/total); high=float(e[radius>.5].sum()/total)
    p=(e/total).reshape(-1); ent=float(-(p[p>0]*np.log(p[p>0])).sum()/np.log(p.size))
    eh=float(e[xx>yy].sum()); ev=float(e[yy>xx].sum())
    diag=float(e[(np.abs(xx-yy)<=1)&((xx+yy)>0)].sum()/total)
    hc=np.abs(c[radius>.5]); near=float(np.mean(hc <= max(1e-8,float(np.max(np.abs(c)))*1e-3))) if hc.size else 0.0
    return _finite([dc,low,mid,high,high/(low+1e-8),ent,(eh-ev)/(eh+ev+1e-8),diag,near])


def _residual_stats(residual: np.ndarray, gray: np.ndarray) -> np.ndarray:
    gx=sobel(gray,axis=1,mode="reflect"); gy=sobel(gray,axis=0,mode="reflect"); grad=np.hypot(gx,gy)
    weighted=float(np.sum(residual*(1+grad))/(np.sum(1+grad)+1e-8))
    block=float(block_boundary_features(residual)[2])
    return _finite([np.mean(residual),np.std(residual),np.quantile(residual,.95),weighted,block])


def patch_features(rgb: np.ndarray, residual75: np.ndarray, residual90: np.ndarray, box: tuple[int,int,int,int]) -> np.ndarray:
    l,t,r,b=box; patch=rgb[t:b,l:r].astype(np.float32)/255; gray=_gray(rgb[t:b,l:r])
    lapv=laplace(gray,mode="reflect"); hp=gray-gaussian_filter(gray,1,mode="reflect")
    med=gray-median_filter(gray,3,mode="reflect")
    channel_res=np.stack([patch[...,i]-gaussian_filter(patch[...,i],1,mode="reflect") for i in range(3)],axis=-1)
    high=_finite([np.mean(np.abs(lapv)),np.std(lapv),np.mean(np.abs(hp)),np.std(hp),
        np.median(np.abs(med-np.median(med))),np.var(hp),*[np.var(channel_res[...,i]) for i in range(3)],
        _corr(channel_res[...,0],channel_res[...,1]),_corr(channel_res[...,0],channel_res[...,2]),_corr(channel_res[...,1],channel_res[...,2])])
    jpeg=block_boundary_features(gray); freq=dct_features(gray)
    q75=residual75[t:b,l:r]; q90=residual90[t:b,l:r]; s75=_residual_stats(q75,gray); s90=_residual_stats(q90,gray)
    mx=patch.max(2); mn=patch.min(2); sat=(mx-mn)/np.maximum(mx,1e-6)
    gx=sobel(gray,axis=1,mode="reflect"); gy=sobel(gray,axis=0,mode="reflect"); mag=np.hypot(gx,gy)
    hist=np.histogram(gray,bins=32,range=(0,1))[0].astype(float); p=hist/(hist.sum()+1e-12); entropy=float(-(p[p>0]*np.log2(p[p>0])).sum()/5)
    orient=(np.arctan2(gy,gx)+np.pi)%(np.pi); oh=np.histogram(orient,bins=8,range=(0,np.pi),weights=mag)[0]; op=oh/(oh.sum()+1e-12)
    oent=float(-(op[op>0]*np.log2(op[op>0])).sum()/3)
    local=_finite([np.mean(gray),np.std(gray),np.mean(sat),np.std(sat),entropy,np.mean(mag),np.std(mag),
        (np.mean(np.abs(gx))-np.mean(np.abs(gy)))/(np.mean(np.abs(gx))+np.mean(np.abs(gy))+1e-8),
        np.mean(mag>(np.mean(mag)+np.std(mag))),oent,np.var(lapv),_corr(patch[...,0],patch[...,1]),_corr(patch[...,0],patch[...,2]),_corr(patch[...,1],patch[...,2])])
    out=np.concatenate([high,jpeg,freq,s75,s90,s75-s90,local]).astype(np.float32)
    if out.shape!=(55,) or not np.isfinite(out).all(): raise ValueError(f"Invalid forensic vector {out.shape}")
    return out


def extract_image(image: Image.Image) -> np.ndarray:
    rgb=prepare_rgb(image); gray=_gray(rgb)
    r75=np.abs(gray-_gray(recompress(rgb,75))); r90=np.abs(gray-_gray(recompress(rgb,90)))
    boxes=grid_boxes(rgb.shape[1],rgb.shape[0],8)
    return np.stack([patch_features(rgb,r75,r90,box) for box in boxes]).astype(np.float32)


def _extract_path(path_text: str) -> np.ndarray:
    with Image.open(Path(path_text)) as image:
        return extract_image(image)


def extract_frame(frame: pd.DataFrame, data_root: Path, output: Path, workers: int=0) -> dict[str,float|int|str]:
    rows=[]; started=perf_counter(); ordered=frame.reset_index(drop=True)
    paths=[]
    for path_text in ordered.image_path.astype(str):
        path=Path(path_text); paths.append(str(path if path.is_absolute() else data_root/path))
    def record(i:int,features:np.ndarray)->None:
        rows.append(features); completed=i+1
        if completed==1 or completed%25==0 or completed==len(ordered):
            elapsed=perf_counter()-started
            print(f"feature extraction {completed}/{len(ordered)} ({elapsed:.1f}s)",flush=True)
    if workers>1:
        try:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for i,features in enumerate(pool.map(_extract_path,paths,chunksize=4)): record(i,features)
        except Exception as exc:
            failed_id=str(ordered.iloc[min(len(rows),len(ordered)-1)].id)
            raise RuntimeError(f"{failed_id}:{type(exc).__name__}:{exc}") from exc
    else:
        for i,path in enumerate(paths):
            try: record(i,_extract_path(path))
            except Exception as exc: raise RuntimeError(f"{ordered.iloc[i].id}:{type(exc).__name__}:{exc}") from exc
    features=np.stack(rows); output.parent.mkdir(parents=True,exist_ok=True)
    payload={"ids":frame.id.astype(str).to_numpy(dtype=str),"labels":frame.label.astype(np.int16).to_numpy(),
      "fold":frame.fold.astype(np.int16).to_numpy(),"row_index":frame.row_index.astype(np.int64).to_numpy(),
      "patch_features":features,"feature_names":np.asarray(FEATURE_NAMES)}
    for col in ("type","country","subtype","is_digital","width","height","megapixels","bytes_per_megapixel","jpeg_quality_estimate_luma"):
        if col in frame: payload[col]=frame[col].astype(str).to_numpy(dtype=str)
    np.savez_compressed(output,**payload)
    return {"rows":len(frame),"patches":int(features.shape[1]),"dim":int(features.shape[2]),"seconds":perf_counter()-started,"bytes":output.stat().st_size}


def load_cache(path: Path) -> dict[str,np.ndarray]:
    with np.load(path,allow_pickle=False) as data: out={k:data[k] for k in data.files}
    if out["patch_features"].ndim!=3 or not np.isfinite(out["patch_features"]).all(): raise ValueError("Invalid cache")
    return out

