"""Bounded inert reader of only file.info data-frame row-name metadata."""

from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'e299'))
from xdr_e299 import Reader,Unsupported,inflate,need

MAX_PACKAGE_FILES=120000
MAX_CATALOG_ROWS=1_500_000
MAX_COLUMNS=24
MAX_ATTRS=24
MAX_DEPTH=12


class CatalogReader(Reader):
    def __init__(self,raw):
        super().__init__(raw)
        self.frames=0
        self.row_events=0

    def header(self):
        need(bytes(self.raw[:2])==b'X\n','only R XDR header permitted')
        self.advance(2)
        version=self.int32()
        created,required=self.int32(),self.int32()
        need(version in (2,3) and 0<created<0x100000 and 0<required<0x100000,'R format header unsupported')
        if version==3:
            n=self.length(128)
            p=self.advance(n)
            need(bytes(self.raw[p:p+n]) in (b'UTF-8',b'ASCII',b'latin1',b'ISO-8859-1',b'UTF8',b'ANSI_X3.4-1968'),
                 'unrecognized native encoding')
        return version

    def skip_field(self,depth=0):
        need(depth<=MAX_DEPTH,'inert column structure too deep')
        flags=self.flag()
        if flags in (0,254):
            return None
        sxp=flags&255
        need(not flags&1024,'unexpected tagged vector')
        if sxp==9:
            need(not flags&512,'unexpected attributed string')
            n=self.int32()
            need(-1<=n<=1<<20,'excluded string length outside bounded input')
            if n>=0:
                self.advance(n)
            return None
        if sxp in (10,13,14,16,19):
            n=self.length(MAX_CATALOG_ROWS)
            if sxp in (10,13,14):
                self.advance((8 if sxp==14 else 4)*n)
            elif sxp==16:
                for _ in range(n):
                    self.string(False)
            else:
                for _ in range(n):
                    self.skip_field(depth+1)
        else:
            raise Unsupported('non-inert or unsupported file information column type')
        if flags&512:
            self.attrs(frozenset(),depth+1)
        return n

    def attrs(self,allowed,depth=0):
        need(depth<=MAX_DEPTH,'inert attribute structure too deep')
        kept={}
        unique=set()
        for _ in range(MAX_ATTRS):
            mark=self.flag()
            if mark in (0,254):
                return kept
            need(mark==1026,'unexpected tagged R attribute shape')
            name=self.symbol()
            need(name not in unique,'repeated file information attribute')
            unique.add(name)
            if name in allowed:
                cap=MAX_PACKAGE_FILES if name in ('names','row.names') else MAX_COLUMNS
                kept[name]=self.vector(cap,read_value=True)
            else:
                self.skip_field(depth+1)
        raise Unsupported('too many inert attributes')

    def frame(self):
        flags=self.flag()
        need(flags in (19+512,19+512+256),'file information data frame required')
        columns=self.length(MAX_COLUMNS)
        need(columns>0,'file information has no columns')
        lengths=[self.skip_field() for _ in range(columns)]
        outer=self.attrs(frozenset(('class','names','row.names')))
        identity=outer.get('row.names')
        colnames=outer.get('names')
        need(outer.get('class')==('data.frame',) and isinstance(identity,tuple) and identity and
             isinstance(colnames,tuple) and len(colnames)==columns and
             len(set(colnames))==columns and all(isinstance(n,str) and n for n in colnames) and
             all(n==len(identity) for n in lengths) and all(isinstance(s,str) for s in identity),
             'documented frame does not have complete literal filename row names')
        self.frames+=1
        self.row_events+=len(identity)
        need(self.frames<=MAX_PACKAGE_FILES and self.row_events<=MAX_CATALOG_ROWS,'catalog frame or record budget exceeded')
        return identity

    def current(self):
        vers=self.header()
        items=self.frame()
        need(self.at==len(self.raw),'current object ends after exact metadata frame')
        return items,vers

    def archive(self):
        vers=self.header()
        need(self.flag() in (19+512,19+512+256),'archive root is not a named list')
        n=self.length(MAX_PACKAGE_FILES)
        need(n>0,'archive named list is empty')
        chunks=[self.frame() for _ in range(n)]
        names=self.attrs(frozenset(('names',))).get('names')
        need(isinstance(names,tuple) and len(names)==n and all(isinstance(g,str) and g for g in names) and
             len(set(names))==n and self.at==len(self.raw),'archive complete opaque family list not reconciled')
        return list(zip(names,chunks,strict=True)),vers


def project(raw,role):
    payload,codec=inflate(raw)
    reader=CatalogReader(payload)
    result,version=reader.archive() if role=='archive' else reader.current()
    return result,{'role':role,'decoded_rds_bytes':len(payload),'compression':codec,
                   'R_XDR_version':version,'frames':reader.frames,'raw_filename_rows':reader.row_events,
                   'disallowed_column_values_decoded':0,'filesystem_timestamp_values_decoded_as_clock':0}
