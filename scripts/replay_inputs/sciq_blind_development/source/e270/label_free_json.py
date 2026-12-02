"""Project selected values from a JSON record without decoding other value spans."""
import json
import re


STRING = re.compile(rb'"(?:[^"\\\x00-\x1f]|\\[^\r\n])*"')
ATOM = re.compile(rb'(?:null|true|false|-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[Ee][+-]?[0-9]+)?)')
BLANK = b' \t\r\n'


def need(ok, message):
    if not ok:
        raise ValueError(message)


def decode_value(raw):
    def distinct(items):
        out = dict(items)
        need(len(items) == len(out), 'duplicate projected key')
        return out
    return json.loads(raw, object_pairs_hook=distinct)


def projection(data, fields):
    """Authenticated physical JSON line supplied by caller. Decode only requested keys' values."""
    encoded = {json.dumps(key).encode(): key for key in fields}
    output, keys = {}, set()

    def clear(i):
        while i < len(data) and data[i] in BLANK:
            i += 1
        return i

    def string(i):
        hit = STRING.match(data, i)
        need(hit is not None, 'malformed JSON quote frame')
        return hit.end()

    def end_value(i):
        char = data[i:i + 1]
        if char == b'"':
            return string(i)
        if char in (b'{', b'['):
            expect = []
            while i < len(data):
                col = data[i]
                if col == ord('"'):
                    i = string(i)
                    continue
                if col in b'{[':
                    expect.append(ord('}') if col == ord('{') else ord(']'))
                if col in b'}]':
                    need(expect and expect.pop() == col, 'unmatched JSON framed value')
                    if not expect:
                        return i+1
                i += 1
            raise ValueError('unterminated JSON value')
        hit = ATOM.match(data, i)
        need(hit is not None, 'unexpected JSON value prefix')
        return hit.end()

    start = clear(0)
    need(data[start:start+1] == b'{', 'expected outer JSON object')
    pos = clear(start + 1)
    while data[pos:pos + 1] != b'}':
        last = string(pos)
        key = data[pos:last]
        need(key not in keys, 'repeated original JSON key')
        keys.add(key)
        colon = clear(last)
        need(data[colon:colon+1] == b':', 'malformed JSON property')
        begin = clear(colon + 1)
        tail = end_value(begin)
        if key in encoded:
            output[encoded[key]] = decode_value(data[begin:tail])
        pos = clear(tail)
        if data[pos:pos+1] == b'}':
            break
        need(data[pos:pos+1] == b',', 'malformed JSON separator')
        pos = clear(pos + 1)
        need(data[pos:pos+1] != b'}', 'trailing JSON separator')
    need(clear(pos+1) == len(data) and set(output) == set(fields), 'projected source fields absent or extra bytes')
    return output
