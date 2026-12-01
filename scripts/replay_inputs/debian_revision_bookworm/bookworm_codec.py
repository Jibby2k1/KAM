"""Trial Bookworm tag extension of the fixed Debian revision record codec."""
import debian_revision_codec as base


BOOKWORM = b"bookworm"
BOOKWORM_TAG = 3
SCHEMA_BYTES = base.SCHEMA_BYTES + bytes((len(BOOKWORM),)) + BOOKWORM


class BookwormCodec(base.Codec):
    """Keep all old encodings and allocate the next byte tag for Bookworm."""
    def encode_key(self, address, *, padded=False):
        if address.codename != BOOKWORM:
            return super().encode_key(address, padded=padded)
        if address[2:] != base.FIXED_SCOPE:
            raise ValueError("address outside Bookworm main amd64 Version scope")
        package = base.canonical_bytes(address.package, base.PACKAGE_PATTERN, self.package_bound, "package")
        return bytes((BOOKWORM_TAG,)) + base.encode_span(package, self.package_bound, padded)

    def decode_key(self, frame, *, padded=False):
        if not frame or frame[0] != BOOKWORM_TAG:
            return super().decode_key(frame, padded=padded)
        package = base.decode_span(frame[1:], self.package_bound, padded)
        base.canonical_bytes(package, base.PACKAGE_PATTERN, self.package_bound, "package")
        return base.Address(package, BOOKWORM, *base.FIXED_SCOPE)
