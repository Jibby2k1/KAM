"""Read a bounded, inert subset of R XDR saveRDS for repository character tables."""
from dataclasses import dataclass
from io import BytesIO
import bz2
import lzma
import struct
import zlib

CAP=512*1024
VEC_LIMIT=40000
NODE_LIMIT=45000


def ensure(ok, msg):
    if not ok:
        raise ValueError(msg)


def decompress(raw):
    if raw.startswith(b'\xfd7zXZ\0'):
        decoded=lzma.LZMADecompressor(format=lzma.FORMAT_XZ,memlimit=32<<20)
        data=decoded.decompress(raw,max_length=CAP+1)
        end,extra=decoded.eof,decoded.unused_data
    elif raw.startswith(b'\x1f\x8b'):
        decoded=zlib.decompressobj(31)
        data=decoded.decompress(raw,CAP+1)
        end,extra=decoded.eof,decoded.unused_data
    elif raw.startswith(b'BZh'):
        decoded=bz2.BZ2Decompressor()
        data=decoded.decompress(raw,max_length=CAP+1)
        end,extra=decoded.eof,decoded.unused_data
    else:
        data,end,extra=raw,True,b''
    ensure(len(data)<=CAP and end and not extra,'RDS decoded cap or stream boundary failed')
    return data


@dataclass
class Node:
    sxp: int
    value: object
    attributes: dict | None=None


class Reader:
    def __init__(self,data):
        self.r=BytesIO(data)
        self.symbols=[]
        self.n=0
        ensure(self.exact(2)==b'X\n','require XDR saveRDS')
        fmt=self.integer()
        ensure(fmt in (2,3),'unsupported R serialization version')
        writer,reader=self.integer(),self.integer()
        ensure(0<writer<0x100000 and 0<reader<0x100000,'invalid R version header')
        if fmt==3:
            encoding=self.exact(self.length(255))
            ensure(encoding.decode('ascii').isalnum() or encoding in (b'UTF-8',b'latin-1'),
                   'unsupported R native encoding marker')

    def exact(self,n):
        ensure(n>=0,'negative byte count')
        v=self.r.read(n)
        ensure(len(v)==n,'truncated RDS value')
        return v

    def integer(self):
        return struct.unpack('>i',self.exact(4))[0]

    def length(self,limit=VEC_LIMIT):
        n=self.integer()
        ensure(0<=n<=limit,'R element length outside bounded index subset')
        return n

    def item(self,depth=0):
        self.n+=1
        ensure(depth<=80 and self.n<=NODE_LIMIT,'RDS object budget exceeded')
        t=self.integer()
        sxp=t&255
        has_attrs=bool(t&512)
        has_tag=bool(t&1024)
        read=lambda:self.item(depth+1)
        if t in (254,0):
            return None
        if sxp==255:
            i=t>>8 or self.integer()
            ensure(1<=i<=len(self.symbols),'unbound R symbol reference')
            return self.symbols[i-1]
        if sxp==1 and not (has_attrs or has_tag):
            name=read()
            ensure(isinstance(name,Node) and name.sxp==9 and name.value is not None,'unsupported R symbol')
            node=Node(sxp,name.value)
            self.symbols.append(node)
            return node
        if sxp==2:
            ensure(has_tag and not has_attrs,'expected tagged attribute pairlist')
            tag,value,rest=read(),read(),read()
            ensure(isinstance(tag,Node) and tag.sxp==1 and (rest is None or rest.sxp==2),'invalid R attribute list')
            return Node(sxp,(tag.value,value,rest))
        ensure(not has_tag,'unexpected R vector tag')
        if sxp==9:
            n=self.integer()
            ensure(-1<=n<=CAP,'CHARSXP byte count exceeds bounded index')
            raw=self.exact(n) if n!=-1 else None
            value=None if raw is None else raw.decode('latin-1' if (t>>12)&4 else 'utf-8',errors='strict')
        elif sxp in (10,13,14):
            width=8 if sxp==14 else 4
            fmt='d' if sxp==14 else 'i'
            value=[struct.unpack('>'+fmt,self.exact(width))[0] for _ in range(self.length())]
        elif sxp in (16,19):
            value=[read() for _ in range(self.length())]
        else:
            raise ValueError('unsupported R object type')
        attributes={}
        if has_attrs:
            cur=read()
            while cur is not None:
                ensure(cur.sxp==2,'invalid R vector attributes')
                name,child,cur=cur.value
                ensure(name not in attributes,'duplicate R vector attribute')
                attributes[name]=child
        return Node(sxp,value,attributes)

    def root(self):
        x=self.item()
        ensure(x is not None and not self.r.read(1),'empty or trailing RDS bytes')
        return x


def strings(node):
    ensure(isinstance(node,Node) and node.sxp==16 and
           all(isinstance(c,Node) and c.sxp==9 for c in node.value),'R character vector required')
    return [c.value for c in node.value]


def table(raw):
    node=Reader(decompress(raw)).root()
    at=node.attributes
    if node.sxp==16 and 'dim' in at and 'dimnames' in at:
        dim,names=at['dim'],at['dimnames']
        ensure(dim.sxp==13 and len(dim.value)==2 and names.sxp==19 and len(names.value)==2,'R matrix metadata invalid')
        n,k=dim.value
        columns=strings(names.value[1])
        data=strings(node)
        ensure(0<n<=2000 and 0<k==len(columns)<=160 and len(data)==n*k,'invalid bounded R matrix dimensions')
        out=[dict(zip(columns,(data[c*n+i] for c in range(k)),strict=True)) for i in range(n)]
    elif node.sxp==19 and 'names' in at and 'class' in at and strings(at['class'])==['data.frame']:
        columns=strings(at['names'])
        data=[strings(c) for c in node.value]
        ensure(0<len(columns)==len(data)<=160 and data and 0<len(data[0])<=2000 and
               all(len(c)==len(data[0]) for c in data),'invalid bounded R data-frame dimensions')
        out=[dict(zip(columns,row,strict=True)) for row in zip(*data,strict=True)]
    else:
        raise ValueError('not a supported plain R character table')
    ensure(all(isinstance(c,str) and c for c in columns) and len(set(columns))==len(columns),'invalid R index field names')
    return set(columns),out
