from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from ponyo.codec import encode_image,decode_image,inspect_file
from ponyo.transforms import ycocg_r_forward,ycocg_r_inverse
from ponyo.predict import signed_to_unsigned,unsigned_to_signed
from ponyo.entropy import encode_bytes,decode_bytes

def test_transform_roundtrip():
    rng=np.random.default_rng(1);x=rng.integers(0,256,(20,17,3),dtype=np.uint8).astype(np.int32)
    assert np.array_equal(ycocg_r_inverse(ycocg_r_forward(x)),x)

def test_signed_mapping():
    for x in range(-1000,1001):assert unsigned_to_signed(signed_to_unsigned(x))==x

@pytest.mark.parametrize("size",[0,1,2,100,1024])
def test_entropy_roundtrip(size):
    raw=np.random.default_rng(size).integers(0,256,size=size,dtype=np.uint8).tobytes()
    assert decode_bytes(encode_bytes(raw),len(raw))==raw

@pytest.mark.parametrize("channels,mode",[(3,"RGB"),(4,"RGBA")])
def test_image_roundtrip(tmp_path:Path,channels:int,mode:str):
    arr=np.random.default_rng(channels).integers(0,256,(8,11,channels),dtype=np.uint8)
    src=tmp_path/"input.png";packed=tmp_path/"output.ponyo";decoded=tmp_path/"decoded.png"
    Image.fromarray(arr,mode=mode).save(src)
    encode_image(src,packed);decode_image(packed,decoded)
    with Image.open(decoded) as im:got=np.asarray(im)
    assert np.array_equal(got,arr)
    assert inspect_file(packed)["header"]["pixel_sha256"]

def test_corrupt_magic(tmp_path:Path):
    src=tmp_path/"input.png";packed=tmp_path/"output.ponyo"
    Image.fromarray(np.zeros((2,2,3),dtype=np.uint8)).save(src)
    encode_image(src,packed);data=bytearray(packed.read_bytes());data[0]=0;packed.write_bytes(data)
    with pytest.raises(Exception):inspect_file(packed)
