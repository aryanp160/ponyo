"""High-level Ponyo encoder and decoder."""
from __future__ import annotations
import hashlib, json, struct
from pathlib import Path
from PIL import Image
import numpy as np
from numpy.typing import NDArray
from .entropy import encode_bytes, decode_bytes
from .errors import FormatError, IntegrityError
from .predict import build_residuals, reconstruct
from .transforms import transform_pixels, inverse_pixels

MAGIC=b"PONY"
VERSION=1
PREFIX=struct.Struct(">4sBI")
MAX_HEADER=1<<20
MAX_PIXELS=100_000_000

def _canonical(path:Path)->tuple[NDArray[np.uint8],str]:
    with Image.open(path) as im:
        if im.mode not in ("RGB","RGBA"):
            im=im.convert("RGBA" if "A" in im.getbands() else "RGB")
        return np.asarray(im,dtype=np.uint8).copy(),im.mode

def _varint(value:int)->bytes:
    out=bytearray()
    while value>=0x80:
        out.append((value&0x7f)|0x80); value>>=7
    out.append(value)
    return bytes(out)

def _decode_varints(data:bytes,count:int)->list[int]:
    out=[]; value=shift=0
    for b in data:
        value|=(b&0x7f)<<shift
        if b&0x80:
            shift+=7
            if shift>63: raise FormatError("varint overflow")
        else:
            out.append(value); value=shift=0
            if len(out)==count: break
    if len(out)!=count: raise FormatError("truncated residual values")
    return out

def encode_image(source:str|Path,destination:str|Path)->dict[str,object]:
    src,dst=Path(source),Path(destination)
    pixels,mode=_canonical(src)
    h,w,c=pixels.shape
    if h*w>MAX_PIXELS: raise ValueError("image exceeds pixel limit")
    transformed,transform=transform_pixels(pixels)
    residuals,modes=build_residuals(transformed)
    raw_values=b"".join(_varint(int(v)) for v in residuals.ravel())
    raw_modes=modes.tobytes()
    stream=raw_values+raw_modes
    payload=encode_bytes(stream)
    digest=hashlib.sha256(pixels.tobytes()).hexdigest()
    header={"width":w,"height":h,"mode":mode,"channels":c,"transform":transform,
            "predictor":"adaptive-per-sample-v1","samples":h*w*c,"value_bytes":len(raw_values),
            "raw_bytes":len(stream),"pixel_sha256":digest,"entropy":"adaptive-arithmetic-32-v1"}
    header_bytes=json.dumps(header,separators=(",",":"),sort_keys=True).encode()
    if len(header_bytes)>MAX_HEADER: raise ValueError("header too large")
    dst.parent.mkdir(parents=True,exist_ok=True)
    dst.write_bytes(PREFIX.pack(MAGIC,VERSION,len(header_bytes))+header_bytes+payload)
    return {"width":w,"height":h,"input_bytes":src.stat().st_size,"output_bytes":dst.stat().st_size,
            "bits_per_pixel":dst.stat().st_size*8/(w*h),"sha256":digest}

def _load(source:str|Path)->tuple[dict[str,object],bytes]:
    data=Path(source).read_bytes()
    if len(data)<PREFIX.size: raise FormatError("truncated file prefix")
    magic,version,hlen=PREFIX.unpack_from(data)
    if magic!=MAGIC: raise FormatError("invalid Ponyo magic")
    if version!=VERSION: raise FormatError(f"unsupported version {version}")
    if hlen>MAX_HEADER or len(data)<PREFIX.size+hlen: raise FormatError("invalid header length")
    try: header=json.loads(data[PREFIX.size:PREFIX.size+hlen])
    except (ValueError,UnicodeDecodeError) as exc: raise FormatError("invalid JSON header") from exc
    return header,data[PREFIX.size+hlen:]

def decode_image(source:str|Path,destination:str|Path)->dict[str,object]:
    header,payload=_load(source)
    try:
        w,h,c=int(header["width"]),int(header["height"]),int(header["channels"])
        count=int(header["samples"]); value_bytes=int(header["value_bytes"]); raw_bytes=int(header["raw_bytes"])
        if w<=0 or h<=0 or w*h>MAX_PIXELS or c not in (3,4) or count!=w*h*c:
            raise ValueError
        if not 0<=value_bytes<=raw_bytes<=count*11:
            raise ValueError
    except (KeyError,TypeError,ValueError) as exc: raise FormatError("invalid dimensions or lengths") from exc
    try: stream=decode_bytes(payload,raw_bytes)
    except Exception as exc: raise FormatError("entropy decoding failed") from exc
    if len(stream)!=raw_bytes: raise FormatError("decoded stream length mismatch")
    values=_decode_varints(stream[:value_bytes],count)
    mode_bytes=stream[value_bytes:]
    if len(mode_bytes)!=count or any(x>3 for x in mode_bytes): raise FormatError("bad predictor data")
    residuals=np.asarray(values,dtype=np.int64).reshape((h,w,c))
    modes=np.frombuffer(mode_bytes,dtype=np.uint8).reshape((h,w,c))
    samples=reconstruct(residuals,modes)
    try: pixels=inverse_pixels(samples,str(header["transform"]))
    except Exception as exc: raise FormatError("invalid reconstructed samples") from exc
    digest=hashlib.sha256(pixels.tobytes()).hexdigest()
    if digest!=header.get("pixel_sha256"): raise IntegrityError("pixel SHA-256 mismatch")
    dst=Path(destination); dst.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(pixels,mode=str(header["mode"])).save(dst)
    return {"width":w,"height":h,"sha256":digest,"output":str(dst)}

def inspect_file(source:str|Path)->dict[str,object]:
    header,payload=_load(source)
    return {"version":VERSION,"file_bytes":Path(source).stat().st_size,"payload_bytes":len(payload),"header":header}
