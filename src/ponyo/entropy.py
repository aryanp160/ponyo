"""Deterministic adaptive arithmetic coder for bytes."""
from __future__ import annotations

_TOP=1<<32
_HALF=1<<31
_Q1=1<<30
_Q3=3<<30

def encode_bytes(data: bytes) -> bytes:
    low, high, pending = 0, _TOP-1, 0
    out=bytearray()
    freq=[1]*256
    def emit(bit:int)->None:
        nonlocal pending
        out.append(bit)
        out.extend([1-bit]*pending)
        pending=0
    for symbol in data:
        total=sum(freq); cum=sum(freq[:symbol]); span=high-low+1
        high=low+(span*(cum+freq[symbol])//total)-1
        low=low+(span*cum//total)
        while True:
            if high<_HALF: emit(0)
            elif low>=_HALF:
                emit(1); low-=_HALF; high-=_HALF
            elif low>=_Q1 and high<_Q3:
                pending+=1; low-=_Q1; high-=_Q1
            else: break
            low=(low<<1)&(_TOP-1); high=((high<<1)|1)&(_TOP-1)
        freq[symbol]+=1
        if sum(freq)>=1<<15: freq=[max(1,x//2) for x in freq]
    pending+=1
    emit(0 if low<_Q1 else 1)
    # Pack MSB-first; implicit trailing zero padding is sufficient for decoder initialization.
    packed=bytearray((len(out)+7)//8)
    for i,bit in enumerate(out): packed[i//8]|=bit<<(7-(i%8))
    return len(out).to_bytes(8,"big")+bytes(packed)

def decode_bytes(payload:bytes,output_size:int)->bytes:
    if len(payload)<8: raise ValueError("truncated arithmetic stream")
    bit_count=int.from_bytes(payload[:8],"big")
    if output_size<0 or output_size>1_000_000_000 or bit_count>(len(payload)-8)*8:
        raise ValueError("invalid arithmetic stream length")
    packed=payload[8:]
    pos=0
    def read_bit()->int:
        nonlocal pos
        if pos>=bit_count: return 0
        bit=(packed[pos//8]>>(7-(pos%8)))&1; pos+=1; return bit
    code=0
    for _ in range(32): code=(code<<1)|read_bit()
    low,high=0,_TOP-1
    freq=[1]*256; out=bytearray()
    for _ in range(output_size):
        total=sum(freq); span=high-low+1
        value=((code-low+1)*total-1)//span
        cum=0; symbol=0
        for symbol,f in enumerate(freq):
            if cum+f>value: break
            cum+=f
        high=low+(span*(cum+freq[symbol])//total)-1
        low=low+(span*cum//total)
        while True:
            if high<_HALF: pass
            elif low>=_HALF:
                low-=_HALF; high-=_HALF; code-=_HALF
            elif low>=_Q1 and high<_Q3:
                low-=_Q1; high-=_Q1; code-=_Q1
            else: break
            low=(low<<1)&(_TOP-1); high=((high<<1)|1)&(_TOP-1)
            code=((code<<1)|read_bit())&(_TOP-1)
        freq[symbol]+=1
        if sum(freq)>=1<<15: freq=[max(1,x//2) for x in freq]
        out.append(symbol)
    return bytes(out)
