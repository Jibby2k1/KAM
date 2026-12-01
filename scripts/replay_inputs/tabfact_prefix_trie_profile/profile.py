"""Independent exact-token trie and native tabular-query work accounting."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, product
import json
import os
from pathlib import Path
from statistics import median
from struct import pack


HERE = Path(__file__).resolve().parent


def ensure(condition, reason):
    if not condition:
        raise ValueError(reason)


def hexdigest(raw):
    return sha256(raw).hexdigest()


def read_pinned(path, pin):
    raw = path.read_bytes()
    ensure(hexdigest(raw) == pin, "Pinned source differs for " + path.name)
    return json.loads(raw)


def wire(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def tri(n):
    return n * (n + 1) // 2


def extent(rows):
    sizes = [len(row) for row in rows]
    n = min(sizes)
    for i, col in enumerate(zip(*rows)):
        if len(set(col)) > 1:
            return i
    return n


def exact_batch_cut(rows):
    # GPU append expects at least one unpadded query row per request.
    return min(extent(rows), min(map(len, rows))-1)


def costs(source, shared=0, earlier=0, padded=False):
    """Compare raw work for one shared chain then independent tail rows."""
    n = shared - earlier
    dots = tri(shared) - tri(earlier)
    sizes = [len(row) for row in source]
    if padded:
        sizes = [max(sizes)] * len(sizes)
    return n + sum(x-shared for x in sizes), dots + sum(tri(x)-tri(shared) for x in sizes)


def add_costs(parts):
    t = d = 0
    for positions, pairs in parts:
        t += positions
        d += pairs
    return t, d


def lexical_oracle(rows, root_depth):
    """An independent linear pass over lexical paths after sorting."""
    previous = ()
    count = dots = 0
    for current in sorted(rows):
        lcp = 0
        for a,b in zip(previous,current):
            if a != b:
                break
            lcp += 1
        count += len(current)-lcp
        dots += tri(root_depth+len(current)) - tri(root_depth+lcp)
        previous = current
    return count, dots


class Trie:
    def __init__(self, offset):
        self.offset = offset
        self.children = [{}]
        self.depth = [offset]
        self.parent = [None]
        self.symbol = [None]
        self.ends = [0]

    def add(self, row):
        node = 0
        for token in row:
            child = self.children[node].get(token)
            if child is None:
                child = len(self.depth)
                self.children[node][token] = child
                self.children.append({})
                self.depth.append(self.depth[node]+1)
                self.parent.append(node)
                self.symbol.append(token)
                self.ends.append(0)
            node = child
        self.ends[node] += 1
        return node

    def ancestry(self, end):
        reversed_path = []
        while end > 0:
            reversed_path.append(self.symbol[end])
            end = self.parent[end]
        return tuple(reversed(reversed_path))

    def work(self):
        return len(self.depth)-1, sum(self.depth[1:])

    def topology(self):
        return {
            "branch_points_after_table_cut_including_root": sum(len(c)>1 for c in self.children),
            "max_children_at_any_node": max(map(len,self.children)),
            "distinct_terminal_nodes": sum(n>0 for n in self.ends),
            "request_duplicates": sum(max(0,n-1) for n in self.ends),
            "terminal_nodes_with_children": sum(bool(n) and bool(c) for n,c in zip(self.ends,self.children,strict=True)),
            "max_suffix_depth": max(self.depth) - self.offset,
        }

    def chunks(self, cap):
        by_parent = defaultdict(list)
        for start, descendants in enumerate(self.children):
            if start != 0 and len(descendants) == 1 and not self.ends[start]:
                # This start belongs to a unary segment from an earlier node.
                continue
            for token, child in sorted(descendants.items()):
                segment = [child]
                while len(self.children[child]) == 1 and not self.ends[child]:
                    child = next(iter(self.children[child].values()))
                    segment.append(child)
                width = cap if cap is not None else len(segment)
                position = start
                for i in range(0,len(segment),width):
                    piece = segment[i:i+width]
                    successor = piece[-1]
                    length = len(piece)
                    ensure(self.parent[piece[0]] == position and
                           self.depth[successor] - self.depth[position] == length,
                           "Chunk is not a contiguous trie path")
                    by_parent[position].append((self.symbol[piece[0]],length))
                    position = successor
        count, dots = self.work()
        ensure(sum(length for chunks in by_parent.values() for _,length in chunks) == count and
               sum(tri(self.depth[parent]+length)-tri(self.depth[parent])
                   for parent,chunks in by_parent.items() for _,length in chunks) == dots,
               "Chunk plan did not cover every exact trie node once")
        return by_parent


def independently_checked_trie(rows, offset, head=()):
    t = Trie(offset)
    for row in rows:
        endpoint = t.add(row)
        lhs, rhs = tuple(head)+t.ancestry(endpoint), tuple(head)+tuple(row)
        ensure(pack(f"<{len(lhs)}I",*lhs) == pack(f"<{len(rhs)}I",*rhs), "Ancestry did not match exact token bytes")
    ensure(t.work() == lexical_oracle(rows,offset), "Trie and independent sorted-prefix work differ")
    return t


def dispatch(chunks, tree, same_length):
    logical = Counter({
        "b1_calls": int(tree.offset>0), "b2_calls": 0, "b4_calls": 0,
        "dispatches": int(tree.offset>0), "post_cut_dispatches": 0,
        "padded_positions": tree.offset, "padded_query_key_pairs": tri(tree.offset),
    })
    for parent, found in chunks.items():
        by_length = defaultdict(list)
        for _, length in sorted(found):
            by_length[length if same_length else None].append(length)
        for band in by_length.values():
            start = 0
            while start < len(band):
                available = len(band)-start
                width = 4 if available>=4 else 2 if available>=2 else 1
                stretch = max(band[start:start+width])
                depth = tree.depth[parent]
                logical["padded_positions"] += width*stretch
                logical["padded_query_key_pairs"] += width*(tri(depth+stretch)-tri(depth))
                logical[f"b{width}_calls"] += 1
                logical["dispatches"] += 1
                logical["post_cut_dispatches"] += 1
                start += width
    positions,pairs = tree.work()
    if same_length:
        ensure(logical["padded_positions"] == positions+tree.offset and
               logical["padded_query_key_pairs"] == pairs+tri(tree.offset),
               "Equal sibling length scheduling should have zero padding")
    return dict(logical)


def report_table(entry,caps):
    ensure(set(entry) == {"table_prefix","suffix_batches"} and len(entry["suffix_batches"])>=2,
           "Scoring or identity fields in token-only source")
    head = tuple(entry["table_prefix"])
    grouped = [[tuple(tail) for tail in batch] for batch in entry["suffix_batches"]]
    groups = [[head+tail for tail in batch] for batch in grouped]
    tails = [x for b in grouped for x in b]
    rows = [x for b in groups for x in b]
    p = len(head)
    ensure(p>=64 and all(len(g)==4 for g in grouped[:-1]) and len(grouped[-1]) in (2,4) and
           all(t and len(t)<=4096 and all(type(i) is int and 0<=i<2**32 for i in t) for t in rows),
           "E155 native prompt shape changed")
    ensure(all(t for t in tails) and p == extent(rows), "E155 whole-table cut is not the exact shared prefix length")
    table_head = (p,tri(p))
    original_max = [exact_batch_cut(g) for g in groups]
    ensure(all(r>=p for r in original_max), "Within-batch cut is shorter than the table prefix")
    local = [independently_checked_trie(g,p,head).work() for g in grouped]
    global_tree = independently_checked_trie(tails,p,head)
    result = {
        "full": costs(rows),
        "recompute_table_cut": add_costs(costs(g,p) for g in groups),
        "per_batch_max_cut": add_costs(costs(g,c) for g,c in zip(groups,original_max,strict=True)),
        "whole_table_cut_once": add_costs((table_head,*[costs(g,p,p) for g in groups])),
        "resident_table_then_batch_max": add_costs((table_head,*[costs(g,c,p)
                                          for g,c in zip(groups,original_max,strict=True)])),
        "resident_table_then_claim_mirror": add_costs((table_head,*[
            costs(g[i:i+2],exact_batch_cut(g[i:i+2]),p) for g in groups for i in range(0,len(g),2)])),
        "resident_table_then_batch_trie": add_costs((table_head,*local)),
        "ideal_table_trie": add_costs((table_head,global_tree.work())),
    }
    padded_replay = {
        "full":add_costs(costs(g,padded=True) for g in groups),
        "per_batch_max_cut":add_costs(costs(g,c,padded=True) for g,c in zip(groups,original_max,strict=True)),
        "whole_table_cut_once":add_costs((table_head,*[costs(g,p,p,padded=True) for g in groups])),
    }
    ensure(all(result["ideal_table_trie"][i] <= min(v[i] for v in result.values()) for i in (0,1)),
           "An incomplete plan beats the required prefix union")
    schedules = {}
    for cap in caps:
        key = "uncapped" if cap is None else str(cap)
        plan = global_tree.chunks(cap)
        schedules[key] = {"equal_length_siblings": dispatch(plan,global_tree,True),
                          "ragged_siblings": dispatch(plan,global_tree,False)}
    return {"work":result,"padded_replay":padded_replay,"views":len(rows),
            "b4":sum(len(b)==4 for b in groups),"b2":sum(len(b)==2 for b in groups),
            "root":p,"geometry":global_tree.topology(),"schedules":schedules,
            "whole_table_dispatches":1+len(groups),"ancestry_arrays_verified":len(rows)}


def summarize_tables(parts,caps):
    work = {m:add_costs(p["work"][m] for p in parts) for m in parts[0]["work"]}
    base = work["whole_table_cut_once"]
    ideal = work["ideal_table_trie"]
    gains = Counter()
    units = {}
    for index,key in enumerate(("positions","query_key_pairs")):
        per_table = [1-p["work"]["ideal_table_trie"][index]/p["work"]["whole_table_cut_once"][index] for p in parts]
        units[key] = {"min":min(per_table),"median":median(per_table),"max":max(per_table),
                      "tables_at_least_10pct":sum(g>=.10 for g in per_table)}
        gains[key] = 1-ideal[index]/base[index]
    schedules = {}
    current = sum(p["whole_table_dispatches"] for p in parts)
    for cap in caps:
        k = str(cap) if cap is not None else "uncapped"
        schedules[k]={}
        for kind in ("equal_length_siblings","ragged_siblings"):
            rows = [p["schedules"][k][kind] for p in parts]
            total = Counter()
            for row in rows:
                total.update(row)
            total["over_current_dispatch_ratio"] = total["dispatches"]/current
            schedules[k][kind] = dict(total)
    return {"tables":len(parts),"views":sum(p["views"] for p in parts),
            "b4":sum(p["b4"] for p in parts),"b2":sum(p["b2"] for p in parts),
            "whole_table_dispatches":current,"ancestry_arrays_verified":sum(p["ancestry_arrays_verified"] for p in parts),
            "unpadded_work":{key:{"positions":t,"query_key_pairs":d} for key,(t,d) in work.items()},
            "ideal_savings_over_resident_table_once":dict(gains),"per_table_ideal_savings":units,
            "topology":{"branch_points_total":sum(p["geometry"]["branch_points_after_table_cut_including_root"] for p in parts),
                        "largest_branch_degree":max(p["geometry"]["max_children_at_any_node"] for p in parts),
                        "distinct_terminal_nodes":sum(p["geometry"]["distinct_terminal_nodes"] for p in parts),
                        "complete_prompt_duplicates":sum(p["geometry"]["request_duplicates"] for p in parts),
                        "terminal_nodes_with_children":sum(p["geometry"]["terminal_nodes_with_children"] for p in parts),
                        "max_suffix_depth":max(p["geometry"]["max_suffix_depth"] for p in parts)},
            "sibling_chunk_schedules":schedules}


def fixture():
    cases = tuple(seq for n in (1,2,3) for seq in product((0,1),repeat=n))
    checked = 0
    for size in range(1,len(cases)+1):
        for roster in combinations(cases,size):
            x = independently_checked_trie(roster,3)
            explicit = {query[:h] for query in roster for h in range(1,len(query)+1)}
            ensure(x.work()==(len(explicit),sum(len(p)+3 for p in explicit)),"Explicit prefix set differs")
            checked += 1
    shaped = independently_checked_trie(((9,),(9,1),(9,1,2),(9,1,2),(8,1,2,3)),7)
    ensure(shaped.topology()["terminal_nodes_with_children"]==2 and
           shaped.topology()["request_duplicates"]==1,"Interior terminals or identical requests lost")
    caps = [1,2,3,None]
    for cap in caps:
        plan = shaped.chunks(cap)
        dispatch(plan,shaped,True)
        dispatch(plan,shaped,False)
    print("Independent trie fixture checks",checked,"explicit prefix-set rosters and interior terminals.")
    return {"explicit_prefix_set_rosters":checked,"interior_terminal_and_duplicate_case":True,
            "four_chunk_caps_tested":True}


def run(prior,out):
    lock_raw = (HERE/"execution-lock.json").read_bytes()
    lock = json.loads(lock_raw)
    ensure(lock["frozen_before_source_tokens_opened"] and
           all(hexdigest((HERE/f).read_bytes())==p for f,p in lock["source_sha256"].items()), "E161 pre-data lock failed")
    cfg = json.loads((HERE/"protocol.json").read_bytes())
    geometry = read_pinned(prior/"geometry-aggregate.json",cfg["prior_geometry_sha256"])
    source_cfg = read_pinned(prior/"protocol.json",cfg["prior_protocol_sha256"])
    ensure(geometry["source_seal_sha256"] == cfg["prior_geometry_source_seal_sha256"] and
           geometry["labels_and_model_outputs_opened"] is False and geometry["geometry_passed"],
           "E155 geometry scope differs")
    generated = fixture()
    report, ownership = {}, set()
    for phase, pin in cfg["phases"].items():
        ensure(pin == source_cfg["phase"][phase] and geometry["blinded_gpu_replay_sha256"][phase] == pin["sha256"],
               "Source and appended phase pins differ")
        rows = read_pinned(prior/f"private-{phase}-inputs.json",pin["sha256"])
        exact_ids = {hexdigest(wire(r)) for r in rows}
        ensure(len(exact_ids)==len(rows)==pin["tables"] and exact_ids.isdisjoint(ownership),
               "Duplicate or crossing source group")
        ownership.update(exact_ids)
        parts = [report_table(r,cfg["chunk_caps"]) for r in rows]
        r = summarize_tables(parts,cfg["chunk_caps"])
        ensure(all(r[k]==pin[k] for k in ("tables","views","b4","b2")), "Exact source shape totals differ")
        g = geometry["by_split"][phase]["work"]
        ensure(r["unpadded_work"]["full"]["positions"]==g["unpacked_prompt_tokens"],
               "Full unpadded positions differ from independent E155 source census")
        for method, name in (("full","full"),("per_batch_max_cut","within_batch"),("whole_table_cut_once","per_table")):
            count,pairs=add_costs(t["padded_replay"][method] for t in parts)
            ensure((count,pairs)==(g[f"{name}_tokens"],g[f"{name}_causal_score_pairs"]),
                   "Independently replayed E155 padded diagnostics differ")
        r["previous_padded_arithmetic_reproduced"] = True
        report[phase]=r
    held = report["held"]
    checks = {"total_logical_position_reduction": held["ideal_savings_over_resident_table_once"]["positions"] >=
              cfg["practical_min_total_position_reduction"],
              "total_logical_pair_reduction": held["ideal_savings_over_resident_table_once"]["query_key_pairs"] >=
              cfg["practical_min_total_pair_reduction"],
              "constrained_dispatch_budget":
              held["sibling_chunk_schedules"][str(cfg["candidate_chunk_cap"])]["equal_length_siblings"]
              ["over_current_dispatch_ratio"] <= cfg["practical_max_dispatch_multiplier"]}
    result = {"study":cfg["study"],"execution_lock_sha256":hexdigest(lock_raw),
              "source_geometry_sha256":cfg["prior_geometry_sha256"],
              "frozen_phase_commitments":{k:p["sha256"] for k,p in cfg["phases"].items()},
              "generated_fixture":generated,"phases":report,"routine_replay_checks":checks,
              "routine_replay_promising_under_fixed_rule":all(checks.values()),
              "no_model_outcomes_labels_or_gpu_timing_opened":True}
    with out.open("xb") as f:
        raw=wire(result)
        f.write(raw)
    print("Count-only E161 aggregate SHA-256",hexdigest(raw))


if __name__ == "__main__":
    os.umask(0o077)
    p=ArgumentParser(description=__doc__)
    p.add_argument("--prior",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--fixture",action="store_true")
    a=p.parse_args()
    fixture() if a.fixture else run(a.prior,a.output)
