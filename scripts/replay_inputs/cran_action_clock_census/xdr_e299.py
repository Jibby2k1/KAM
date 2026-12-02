"""Bounded inert R XDR character table projection. Never materializes excluded column values."""

from dataclasses import dataclass
import bz2
import lzma
from struct import unpack_from
import zlib

BOUND=64<<20
CHUNK=65536
MAX_ROWS=800_000
MAX_COLUMNS=32
MAX_STRING=1<<20
MAX_FIELDS=12
REQUIRED=('Date','Time','Action','Package','Version')


class Unsupported(ValueError):
    pass


def need(ok, message):
    if not ok:
        raise Unsupported(message)


def inflate(raw):
    if raw[:2]==b'X\n':
        need(len(raw)<=BOUND,'uncompressed object too large')
        return raw,'uncompressed'
    if raw[:2]==b'\x1f\x8b':
        flavor='gzip'
        decoder=zlib.decompressobj(wbits=31)
    elif raw[:3]==b'BZh':
        flavor='bzip2'
        decoder=bz2.BZ2Decompressor()
    elif raw[:6]==b'\xfd7zXZ\0':
        flavor='xz'
        decoder=lzma.LZMADecompressor(format=lzma.FORMAT_XZ,memlimit=32<<20)
    else:
        raise Unsupported('unrecognized inert RDS compression')
    out=bytearray()
    for offset in range(0,len(raw),CHUNK):
        need(not decoder.eof,'compressed stream has extra body bytes')
        out.extend(decoder.decompress(raw[offset:offset+CHUNK],max_length=BOUND-len(out)+1))
        need(len(out)<=BOUND,'decoded RDS exceeds bounded bytes')
    need(decoder.eof and not decoder.unused_data and len(out)>=20,'incomplete or trailing compressed stream')
    return out,flavor


@dataclass(frozen=True)
class Layout:
    kind: str
    count: int
    names: tuple
    starts: tuple
    version: int


class Reader:
    def __init__(self, raw):
        self.raw=raw
        self.at=0
        self.symbols=[]

    def advance(self,length):
        start=self.at
        self.at+=length
        need(length>=0 and self.at<=len(self.raw),'truncated XDR element')
        return start

    def int32(self):
        return unpack_from('>i',self.raw,self.advance(4))[0]

    def flag(self):
        return unpack_from('>I',self.raw,self.advance(4))[0]

    def length(self,cap):
        n=self.int32()
        need(0<=n<=cap,'XDR vector outside scoped limit')
        return n

    def string(self,read_value=False):
        flags=self.flag()
        need(flags&255==9 and not flags&1536,'CHARSXP string with no attributes required')
        n=self.int32()
        need(-1<=n<=MAX_STRING,'CHARSXP length outside scope')
        if n==-1:
            return None
        p=self.advance(n)
        if not read_value:
            return None
        gp=(flags>>12)&0xffff
        enc='latin-1' if gp&4 else 'utf-8'
        try:
            return bytes(self.raw[p:p+n]).decode(enc)
        except UnicodeError as e:
            raise Unsupported('invalid projected character encoding') from e

    def vector(self,count_cap,read_value=False):
        need(self.flag()==16,'plain character vector required')
        n=self.length(count_cap)
        start=self.at
        if read_value:
            return tuple(self.string(True) for _ in range(n))
        for _ in range(n):
            self.string()
        return n,start

    def symbol(self):
        token=self.flag()
        if token==1:
            label=self.string(True)
            need(label is not None and 0<len(label)<=64 and len(self.symbols)<32,'invalid structural attribute symbol')
            self.symbols.append(label)
            return label
        if token&255==255:
            i=token>>8 or self.int32()
            need(1<=i<=len(self.symbols),'unknown structural symbol reference')
            return self.symbols[i-1]
        raise Unsupported('expected ordinary R symbol')

    def row_names(self):
        t=self.flag()
        if t==254:
            return None
        if t==13:
            n=self.length(MAX_ROWS)
            if n==2:
                a,b=self.int32(),self.int32()
                if a==-2**31 and b<0:
                    return -b
                return 2
            self.advance(4*n)
            return n
        if t==16:
            n=self.length(MAX_ROWS)
            for _ in range(n):
                self.string()
            return n
        raise Unsupported('unsupported opaque row name type')

    def attributes(self,kind):
        values={}
        for _ in range(MAX_FIELDS):
            tag=self.flag()
            if tag in (0,254):
                return values
            need(tag==1026,'expected ordinary tagged structural attribute')
            name=self.symbol()
            need(name not in values,'repeated structural attribute')
            if name in ('names','class'):
                values[name]=self.vector(MAX_COLUMNS,read_value=True)
            elif name=='row.names' and kind=='data.frame':
                values[name]=self.row_names()
            elif name=='dim' and kind=='matrix':
                need(self.flag()==13 and self.length(2)==2,'matrix dimension shape')
                values[name]=(self.int32(),self.int32())
            elif name=='dimnames' and kind=='matrix':
                need(self.flag()==19 and self.length(2)==2,'matrix dimnames are a two-item list')
                values['row.names']=self.row_names()
                values[name]=self.vector(MAX_COLUMNS,read_value=True)
            else:
                raise Unsupported('nonstructural or unsupported table attribute')
        raise Unsupported('too many structural attributes')

    def layout(self):
        need(bytes(self.raw[:2])==b'X\n','only R binary XDR')
        self.advance(2)
        version=self.int32()
        writer,reader=self.int32(),self.int32()
        need(version in (2,3) and 0<writer<0x100000 and 0<reader<0x100000,'unsupported XDR R version prefix')
        if version==3:
            n=self.length(128)
            p=self.advance(n)
            enc=bytes(self.raw[p:p+n])
            need(enc in (b'UTF-8',b'ASCII',b'latin1',b'ISO-8859-1', b'UTF8', b'ANSI_X3.4-1968'),'unrecognized native encoding tag')
        flags=self.flag()
        if flags in (16+512,16+512+256):
            kind='matrix'
            length=self.length(MAX_ROWS*MAX_COLUMNS)
            matrix_start=self.at
            for _ in range(length):
                self.string()
            values_end=self.at
            attrs=self.attributes(kind)
            terminal=self.at
            need('dim' in attrs and 'dimnames' in attrs,'matrix must have explicit dimension names')
            n,k=attrs['dim']
            names=attrs['dimnames']
            need(0<n<=MAX_ROWS and 0<k==len(names)<=MAX_COLUMNS and n*k==length,
                 'matrix dimensions disagree with values')
            self.at=matrix_start
            starts=[]
            for _ in range(k):
                starts.append(self.at)
                for _ in range(n):
                    self.string()
            need(self.at==values_end,'character matrix walk did not preserve framing')
            self.at=terminal
        elif flags in (19+512,19+512+256):
            kind='data.frame'
            k=self.length(MAX_COLUMNS)
            need(k>0,'empty plain data frame')
            columns=[self.vector(MAX_ROWS) for _ in range(k)]
            attrs=self.attributes(kind)
            names=attrs.get('names',())
            n=columns[0][0]
            need(attrs.get('class')==('data.frame',) and n>0 and len(names)==k and
                 all(length==n for length,_ in columns),'regular character data frame required')
            starts=[p for _,p in columns]
        else:
            raise Unsupported('top-level object is not plain supported character table')
        need(self.at==len(self.raw),'trailing bytes after plain R table')
        need(attrs.get('row.names') in (None,n),'row names count violates dimensions')
        need(all(type(name) is str and name for name in names) and len(names)==len(set(names)) and set(REQUIRED)<=set(names),
             'native direct action field schema missing or ambiguous')
        return Layout(kind,n,tuple(names),tuple(starts),version)

    def projected_rows(self, layout):
        positions=[layout.starts[layout.names.index(k)] for k in REQUIRED]
        # Walk five columns independently. Other cell bytes are never copied or decoded.
        for _ in range(layout.count):
            row=[]
            for i,pos in enumerate(positions):
                self.at=pos
                row.append(self.string(True))
                positions[i]=self.at
            yield row
