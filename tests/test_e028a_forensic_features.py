from pathlib import Path
import numpy as np,pandas as pd,pytest
from PIL import Image
from freuid.forensics.patch_features import (FEATURE_NAMES,FAMILIES,block_boundary_features,dct_features,extract_frame,extract_image,grid_boxes,load_cache,recompress)

def images():
 return [Image.new("RGB",(80,64),(30,120,200)),Image.new("L",(9,7),128),Image.new("RGBA",(17,11),(10,20,30,40))]
def test_grid_deterministic_complete_nonoverlap():
 a=grid_boxes(83,67); assert a==grid_boxes(83,67); assert len(a)==64
 mask=np.zeros((67,83),int)
 for l,t,r,b in a: mask[t:b,l:r]+=1
 assert np.all(mask==1)
@pytest.mark.parametrize("image",images())
def test_image_modes_small_and_finite(image):
 x=extract_image(image); assert x.shape==(64,55); assert np.isfinite(x).all()
def test_extraction_deterministic_and_fixed_names():
 im=images()[0]; np.testing.assert_array_equal(extract_image(im),extract_image(im)); assert len(FEATURE_NAMES)==55
 assert [FAMILIES[x].stop-FAMILIES[x].start for x in FAMILIES]==[12,5,9,15,14,55]
def test_dct_ratios_finite_bounded():
 x=dct_features(np.ones((20,30),np.float32)*.5); assert x.shape==(9,); assert np.isfinite(x).all(); assert np.all((x[[0,1,2,3,5,7,8]]>=0)&(x[[0,1,2,3,5,7,8]]<=1))
def test_block_pattern_detected():
 x=np.zeros((64,64),np.float32)
 for i in range(8,64,8): x[:,i:]+=0.1
 patterned=block_boundary_features(x); plain=block_boundary_features(np.zeros_like(x))
 assert patterned[2]>plain[2]
def test_recompression_deterministic_no_file(tmp_path:Path):
 rgb=np.full((32,32,3),127,np.uint8); before=list(tmp_path.iterdir())
 np.testing.assert_array_equal(recompress(rgb,75),recompress(rgb,75)); assert list(tmp_path.iterdir())==before
def test_entropy_gradient_highpass_finite():
 x=extract_image(Image.effect_noise((80,80),20).convert("RGB")); assert np.isfinite(x).all(); assert np.any(x[:,0:12])
def test_cache_roundtrip_alignment(tmp_path:Path):
 root=tmp_path/"data";root.mkdir(); Image.new("RGB",(64,64),(1,2,3)).save(root/"a.png")
 frame=pd.DataFrame({"id":["a"],"label":[1],"fold":[0],"row_index":[7],"image_path":["a.png"],"type":["X/DL"],"country":["X"],"subtype":["DL"],"is_digital":[True]})
 out=tmp_path/"cache.npz"; extract_frame(frame,root,out); cache=load_cache(out)
 assert cache["ids"].tolist()==["a"] and cache["row_index"].tolist()==[7]; assert cache["patch_features"].shape==(1,64,55)
 assert not any(p.suffix.lower() in {".jpg",".jpeg"} for p in tmp_path.rglob("*"))
def test_nonfinite_fails_closed(tmp_path:Path):
 np.savez(tmp_path/"bad.npz",patch_features=np.array([[[np.nan]]]),ids=["x"],labels=[0],fold=[0],row_index=[0])
 with pytest.raises(ValueError): load_cache(tmp_path/"bad.npz")

