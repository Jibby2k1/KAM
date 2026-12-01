"""Tagged put/delete observations over the pinned bounded revision store."""

from dataclasses import dataclass
from enum import IntEnum
from hashlib import sha256
from pathlib import Path

import debian_revision_codec as v1


BASE_SHA256 = "83fb63ed98ce8394b071b3dd8f189cf3ceafe1b9604587a8582fe08401bb5446"
if sha256(Path(v1.__file__).read_bytes()).hexdigest() != BASE_SHA256:
    raise RuntimeError("bounded revision codec source mismatch")


class Opcode(IntEnum):
    PUT = 1
    DELETE = 2


@dataclass(frozen=True)
class Put:
    address: v1.Address
    version: bytes


@dataclass(frozen=True)
class Delete:
    address: v1.Address


@dataclass(frozen=True)
class WriteReceipt:
    operation: Opcode
    touched_bytes: int
    changed_bytes: int


@dataclass(frozen=True)
class ObservationCodec:
    codec: v1.Codec = v1.Codec()
    padded_bytes: int = 256

    def __post_init__(self):
        if self.padded_bytes < self.maximum_wire_bytes:
            raise ValueError("padded envelope cannot hold every admitted observation")

    @property
    def maximum_wire_bytes(self):
        return self.codec.record_bytes + 1

    def encode(self, observation: Put | Delete, *, padded=False) -> bytes:
        if isinstance(observation, Put):
            opcode = Opcode.PUT
            body = self.codec.encode_event(observation.address, observation.version)
        elif isinstance(observation, Delete):
            opcode = Opcode.DELETE
            body = self.codec.encode_key(observation.address)
        else:
            raise ValueError("unsupported typed observation")
        frame = bytes((opcode,)) + body
        return frame.ljust(self.padded_bytes, b"\0") if padded else frame

    def unwrap(self, frame: bytes, *, padded: bool) -> tuple[Opcode, bytes]:
        """Check transport and return the payload for the original codec to validate."""
        if not isinstance(frame, bytes) or len(frame) < 3:
            raise ValueError("short or non-byte observation")
        if padded and len(frame) != self.padded_bytes:
            raise ValueError("wrong padded observation width")
        opcode = Opcode(frame[0])
        key_length = frame[2]
        if key_length > self.codec.package_bound:
            raise ValueError("package exceeds wire envelope")
        end_key = 3 + key_length
        end = end_key
        if opcode is Opcode.PUT:
            if end_key >= len(frame):
                raise ValueError("missing Version length")
            value_length = frame[end_key]
            if not 1 <= value_length <= self.codec.version_bound:
                raise ValueError("invalid present Version length")
            end += 1 + value_length
        if end > len(frame):
            raise ValueError("truncated observation")
        if padded:
            if any(frame[end:]):
                raise ValueError("noncanonical observation padding")
        elif end != len(frame):
            raise ValueError("unexpected observation trailer")
        return opcode, frame[1:end]

    def decode(self, frame: bytes, *, padded=False) -> Put | Delete:
        opcode, body = self.unwrap(frame, padded=padded)
        if opcode is Opcode.PUT:
            return Put(*self.codec.decode_event(body))
        return Delete(self.codec.decode_key(body))


class DeleteEnabledStore(v1.FixedStore):
    """The existing bounded byte state with atomic, address-local deletion."""

    def __init__(self, observation_codec: ObservationCodec, capacity: int, snapshot=None):
        super().__init__(observation_codec.codec, capacity, snapshot)
        self.observations = observation_codec

    def write(self, frame: bytes, *, padded=False) -> WriteReceipt:
        opcode, body = self.observations.unwrap(frame, padded=padded)
        if opcode is Opcode.PUT:
            result = super().write(body)
            return WriteReceipt(opcode, **result)
        address = self.codec.decode_key(body)
        target_key = self.codec.encode_key(address, padded=True)
        slot = self.locate(target_key)
        if slot is None:
            return WriteReceipt(opcode, 0, 0)
        end = slot + self.codec.record_bytes
        changed = sum(byte != 0 for byte in self.state[slot:end])
        self.state[slot:end] = bytes(self.codec.record_bytes)
        return WriteReceipt(opcode, self.codec.record_bytes, changed)
