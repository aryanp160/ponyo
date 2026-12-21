"""Ponyo command-line interface."""
from __future__ import annotations

import csv
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import typer
from PIL import Image

from .codec import decode_image, encode_image, inspect_file

app=typer.Typer(no_args_is_help=True,help="Ponyo lossless image codec")

@app.command()
def encode(source:Path,destination:Path)->None:
    """Encode an image into a .ponyo stream."""
    typer.echo(json.dumps(encode_image(source,destination),indent=2))

@app.command()
def decode(source:Path,destination:Path)->None:
    """Decode a .ponyo stream into an image."""
    typer.echo(json.dumps(decode_image(source,destination),indent=2))

@app.command()
def inspect(source:Path)->None:
    """Display container metadata."""
    typer.echo(json.dumps(inspect_file(source),indent=2))

@app.command()
def verify(source:Path,against:Path)->None:
    """Verify exact reconstructed pixels against a reference image."""
    with tempfile.TemporaryDirectory() as tmp:
        decoded=Path(tmp)/"decoded.png"
        decode_image(source,decoded)
        with Image.open(against) as a,Image.open(decoded) as b:
            alpha = "A" in a.getbands() or a.info.get("transparency") is not None
            am = a.convert("RGBA" if alpha else "RGB")
            bm = b.convert("RGBA" if alpha else "RGB")
            aa,bb=np.asarray(am),np.asarray(bm)
            if aa.shape!=bb.shape or not np.array_equal(aa,bb):
                raise typer.Exit(code=1)
    typer.echo("PASS: pixel-exact reconstruction")

@app.command()
def benchmark(directory:Path,output:Path=Path("benchmark.csv"))->None:
    """Encode images recursively and write a CSV benchmark."""
    rows=[]
    for source in sorted(p for p in directory.rglob("*") if p.suffix.lower() in {".png",".bmp",".webp",".jpg",".jpeg",".tif",".tiff"}):
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/"sample.ponyo"; start=time.perf_counter()
            stats=encode_image(source,target); elapsed=time.perf_counter()-start
            rows.append({"file":str(source),"input_bytes":stats["input_bytes"],"ponyo_bytes":stats["output_bytes"],
                         "bits_per_pixel":stats["bits_per_pixel"],"encode_seconds":elapsed,
                         "ratio":stats["input_bytes"]/max(1,stats["output_bytes"])})
    output.parent.mkdir(parents=True,exist_ok=True)
    fields=list(rows[0]) if rows else ["file","input_bytes","ponyo_bytes","bits_per_pixel","encode_seconds","ratio"]
    with output.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    typer.echo(f"Wrote {len(rows)} records to {output}")
