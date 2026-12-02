// Synthetic-only verification. The only inputs are the frozen frame and local
// registered node-semver installation. No registry or package code I/O.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const frame = JSON.parse(fs.readFileSync(path.join(__dirname, 'FRAME_E375.json'), 'utf8'));
const semverPath = process.argv[2];
assert.ok(semverPath && path.isAbsolute(semverPath));
const semver = require(semverPath);
const localVersion = JSON.parse(fs.readFileSync(path.join(semverPath, 'package.json'), 'utf8')).version;
assert.equal(localVersion, frame.probe.node_semver_version);

const roles = Object.values(frame.roles);
assert.equal(roles.length, 2);
assert.ok(roles[0].anchor_end_utc_inclusive < roles[1].anchor_start_utc);
const members = roles.flatMap(role => role.members);
assert.ok(roles.every(role => role.members.length === 8));
assert.equal(new Set(members.map(unit => unit.package)).size, 16);
assert.equal(new Set(members.map(unit => unit.component)).size, 16);
for (const item of members) {
  assert.match(item.package, /^[a-z][a-z0-9-]*$/);
  assert.equal(item.url, frame.registry + '/' + item.package);
}
assert.equal(frame.request.body_cap_per_role_round_bytes, 8 * frame.request.application_body_cap_bytes);
assert.equal(frame.request.max_all_headers_and_body_bytes,
             32 * (frame.request.application_body_cap_bytes + frame.request.headers_cap_bytes));

const grid = [];
const q = frame.probe;
for (let major = q.min_major; major <= q.max_major; major++) {
  for (let minor = q.min_minor; minor <= q.max_minor; minor++) {
    for (const patch of q.patches) grid.push([major, minor, patch].join('.'));
  }
}
assert.equal(grid.length, q.expected_combinations);
const utc = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$/;
function ms(value) {
  assert.equal(typeof value, 'string');
  assert.match(value, utc);
  const parsed = Date.parse(value);
  assert.ok(Number.isSafeInteger(parsed));
  assert.equal(new Date(parsed).toISOString(), value);
  return parsed;
}
function latest(rows, t) {
  let winner = null;
  let ambiguous = false;
  for (const row of rows) {
    const when = ms(row.published);
    assert.match(row.version, /^(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)$/);
    if (when > t) continue;
    if (winner === null || ms(winner.published) < when) {
      winner = row;
      ambiguous = false;
    } else if (ms(winner.published) === when) {
      ambiguous = true;
    }
  }
  return ambiguous ? null : winner;
}
function engine(value) {
  return typeof value === 'string' && value.trim() && /^[\x20-\x7e]{1,128}$/.test(value)
    ? semver.validRange(value, {loose: false, includePrerelease: false}) : null;
}
function classification(older, newer) {
  if (!older || !newer || !engine(older.node) || !engine(newer.node)) return 'abstain';
  if (older.version === newer.version) return 'quiet';
  if (older.node === newer.node) return 'exact-stable';
  let removed = 0, added = 0;
  const a = new semver.Range(older.node, {loose: false, includePrerelease: false});
  const b = new semver.Range(newer.node, {loose: false, includePrerelease: false});
  for (const candidate of grid) {
    const before = a.test(candidate), after = b.test(candidate);
    removed += Number(before && !after);
    added += Number(!before && after);
  }
  return removed && added ? 'mixed' : removed ? 'narrowed' : added ? 'widened' : 'lexical-only';
}

const rows = [
  {version: '1.2.0', published: '2024-02-01T00:00:00.001Z', node: '^12.22.0 || >=14.17.0'},
  {version: '2.0.0', published: '2024-03-01T13:20:30.451Z', node: '>=18.0.0'},
  {version: '2.1.0', published: '2024-03-01T13:20:30.452Z', node: '>=18.0.0'},
  {version: '1.2.1', published: '2024-04-01T00:00:00.001Z', node: '^12.22.0 || >=14.17.0'},
  {version: '2.2.0', published: '2024-05-01T00:00:00.001Z', node: null},
  {version: '2.3.0', published: '2024-06-01T00:00:00.001Z', node: '*'},
];
const t = ms(rows[1].published);
assert.equal(latest(rows, t - 1).version, '1.2.0');
assert.equal(latest(rows, t).version, '2.0.0');
assert.equal(latest(rows, t + 1).version, '2.1.0');
assert.deepEqual(latest(rows.slice().reverse(), t), latest(rows, t));
assert.equal(classification(latest(rows, t - 1), latest(rows, t)), 'narrowed');
assert.equal(classification(latest(rows, t), latest(rows, t + 1)), 'exact-stable');
assert.equal(classification(latest(rows, t + 1), latest(rows, t + 1000)), 'quiet');
assert.equal(classification(rows[0], {...rows[1], node: '>=14.17.0 || ^12.22.0'}), 'lexical-only');
assert.equal(classification(rows[1], rows[0]), 'widened');
assert.equal(classification(rows[1], {...rows[2], node: '^16 || ^20'}), 'mixed');
assert.equal(latest(rows, ms(rows[3].published)).version, '1.2.1');
assert.ok(semver.lt(rows[3].version, rows[2].version));
assert.equal(latest(rows, ms(rows[4].published)).version, '2.2.0');
assert.equal(classification(rows[3], rows[4]), 'abstain');
assert.equal(latest([...rows, {...rows[1], version: '2.0.1'}], t), null);
assert.throws(() => latest([{...rows[0], published: null}], t));
assert.throws(() => ms('2024-02-30T00:00:00.001Z'));
assert.throws(() => ms('2024-02-01T00:00:00Z'));
assert.equal(engine(null), null);
assert.equal(engine('garbage'), null);
assert.ok(engine('*'));
console.log('Generated only: 16 disjoint project IDs; exact byte/GET bounds; 5,859 probes; cutoff, time/semver, equality and abstention controls passed.');
