import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { readCleartextMessage, readKey, verify } from './openpgp.min.mjs';

const root = dirname(fileURLToPath(import.meta.url));
const keyPins = {
  'archive-key-11.asc': '1f89983e0081fde018f3cc9673a4f27b8dd47936',
  'archive-key-12.asc': 'b8b80b5b623eab6ad8775c45b7c5d7d6350947f8',
  'archive-key-13.asc': '04b54c3cdca79751b16bc6b5225629df75b188bd',
  'release-13.asc': '41587f7db8c774bccf131416762f67a0b2c39de4',
};
const hashing = (buffer) => createHash('sha256').update(buffer).digest('hex');
const archiveKeys = [];
const keyReceipts = {};
for (const [name, fingerprint] of Object.entries(keyPins)) {
  const key = await readFile(join(root, 'keys', name), 'utf8');
  const publicKey = await readKey({ armoredKey: key });
  assert.equal(publicKey.getFingerprint(), fingerprint);
  archiveKeys.push(publicKey);
  keyReceipts[name] = { fingerprint, sha256: hashing(key) };
}
const timestamps = JSON.parse(await readFile(join(root, 'snapshots', 'source-pins.json'), 'utf8'));

async function validSigners(armored, effectiveImport) {
  const date = new Date(effectiveImport.replace(
    /^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z$/,
    '$1-$2-$3T$4:$5:$6Z',
  ));
  assert.ok(Number.isFinite(date.valueOf()));
  const message = await readCleartextMessage({ cleartextMessage: armored });
  const result = await verify({ message, verificationKeys: archiveKeys, date });
  const signatures = await Promise.allSettled(result.signatures.map(async (signature) => {
    assert.equal(await signature.verified, true);
    const key = archiveKeys.find((possible) => possible.getKeys(signature.keyID).length);
    assert.ok(key);
    return {
      primary_fingerprint: key.getFingerprint(),
      verified_signer_key_id: signature.keyID.toHex(),
    };
  }));
  return {
    data: result.data,
    verified: signatures.filter((signature) => signature.status === 'fulfilled').map(({value}) => value),
  };
}

const receipts = [];
for (const [requested, pins] of Object.entries(timestamps)) {
  for (const [codename, pin] of Object.entries(pins.releases)) {
    const directory = join(root, 'snapshots', requested, codename);
    const armored = await readFile(join(directory, 'InRelease'), 'utf8');
    assert.equal(hashing(armored), pin.sha256);
    const actual = await validSigners(armored, pins.effective_import);
    assert.ok(actual.verified.length > 0, `no pinned Debian archive signature for ${requested} ${codename}`);
    assert.equal(typeof actual.data, 'string');
    if (!receipts.length) {
      const altered = armored.replace('Origin: Debian', 'Origin: Altered');
      assert.notEqual(armored, altered);
      assert.equal((await validSigners(altered, pins.effective_import)).verified.length, 0);
    }
    await writeFile(join(directory, 'VerifiedRelease'), actual.data);
    receipts.push({
      requested_import: requested,
      effective_import: pins.effective_import,
      codename,
      inrelease_sha256: pin.sha256,
      verified_content_sha256: hashing(actual.data),
      signers: actual.verified,
    });
  }
}
await writeFile(join(root, 'snapshots', 'signature-pins.json'), JSON.stringify({
  schema: 'verified-debian-inrelease-v1',
  verifier: 'OpenPGP.js 6.3.3',
  module_sha256: hashing(await readFile(join(root, 'openpgp.min.mjs'))),
  keys: keyReceipts,
  negative_control_tampered_cleartext_rejected: true,
  releases: receipts,
}, null, 2) + '\n');
console.log(`Checked trusted Debian signatures for ${receipts.length} envelopes and verified tamper rejection.`);
