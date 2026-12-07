#!/usr/bin/env python3
"""Generate AIG GPU descriptors from the ABC and CULS rewrite libraries."""
import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import re

AIG = Path(__file__).resolve().parents[2] / "src/rwr/rwr_lib.inc"


def array(source, name):
    return re.search(r"\b" + name + r"\b[^=]*=\s*\{(.*?)\};", source, re.S)[1]

def literals(array_text):
    return [int(x, 0) for x in re.findall(r"0[xX][0-9a-fA-F]+|-?\d+", array_text)]

def truth(edges, root):
    values = [0, 0xaaaa, 0xcccc, 0xf0f0, 0xff00]

    def evaluate(lit):
        return values[lit >> 1] ^ (0xffff if lit & 1 else 0)

    for a, b in edges:
        values.append(evaluate(a) & evaluate(b))
    return evaluate(root)

def culs_subgraphs(data, offset, sizes, counts, expected_truths):
    graphs = defaultdict(list)
    for cls, (size, count) in enumerate(zip(sizes, counts)):
        edges = []
        for _ in range(size):
            a, b, ia, ib = data[offset:offset + 4]
            offset += 4
            edges.append((2 * (a + 1) + ia, 2 * (b + 1) + ib))
        for root in data[offset:offset + count]:
            remap = {i: i for i in range(5)}
            result = []

            def recurse(node):
                if node not in remap:
                    a, b = edges[node - 5]
                    pair = tuple(2 * recurse(lit >> 1) + (lit & 1) for lit in (a, b))
                    remap[node] = len(result) + 5
                    result.append(pair)
                return remap[node]

            out = 2 * recurse(root + 1)
            if len(result) > 15:
                raise ValueError(f"CULS class {cls} has an oversized subgraph: {len(result)} ANDs")
            actual_truth = truth(result, out)
            if actual_truth ^ 0xffff == expected_truths[cls]:
                out ^= 1
            elif actual_truth != expected_truths[cls]:
                raise ValueError(f"CULS class {cls}, root {root} has truth {actual_truth:#06x}")
            graphs[cls].append((out, result))
        offset += count
    if offset != len(data):
        raise ValueError("CULS subgraph data length does not match its counts")
    return graphs

def abc_subgraphs(source):
    nodes = literals(array(source, "kSubgraphNodes"))
    records = literals(re.sub(r"//[^\n]*", "", array(source, "kSubgraphRecs")))
    offsets = literals(array(source, "kClassFirst"))
    if len(nodes) % 2 or len(records) % 3:
        raise ValueError("ABC subgraph data contains a partial record")
    edges = list(zip(nodes[::2], nodes[1::2], strict=True))
    graphs = [(root, edges[start:start + count])
              for start, count, root in zip(records[::3], records[1::3], records[2::3], strict=True)]
    if not offsets or offsets[0] != 0 or offsets[-1] != len(graphs) or any(
        start > end for start, end in zip(offsets, offsets[1:])
    ):
        raise ValueError("ABC subgraph offsets do not match its records")
    return [graphs[start:end] for start, end in zip(offsets, offsets[1:])]


def structure(graph):
    root, edges = graph
    nodes = [(0, i) for i in range(5)]

    def literal(lit):
        return lit & 1, nodes[lit >> 1]

    for a, b in edges:
        nodes.append((1, *sorted((literal(a), literal(b)))))
    return literal(root)


def merge_class(abc, culs):
    unique = {}
    for graph in (*abc, *culs):
        unique.setdefault(structure(graph), graph)
    return list(unique.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("culs", type=Path, help="Path to the CULS source checkout")
    parser.add_argument("output", type=Path, help="Path to the generated C++ include")
    parser.add_argument("--merge-abc", action="store_true", help="Include ABC structures in the resident library")
    args = parser.parse_args()
    culs_library = args.culs / "src/algorithms/rewrite_library.inc"
    culs = literals(array(culs_library.read_text(), "LIBRARY"))
    aig = AIG.read_text()
    npn = literals(array(aig, "kNpnTable"))
    aig_perm = literals(array(aig, "kPerms4"))
    first = literals(array(aig, "kClassFirst"))
    truths = literals(array(aig, "kClassTruth"))
    phases = culs[:65536]
    permutations = culs[65536:2 * 65536]
    permutation_rows = culs[2 * 65536:2 * 65536 + 96]
    if permutation_rows != aig_perm:
        raise ValueError("CULS and ABC use different input permutation rows")
    clmap = culs[2 * 65536 + 96:3 * 65536 + 96]
    offset = 3 * 65536 + 96
    sizes = culs[offset:offset + 222]
    counts = culs[offset + 222:offset + 444]
    exact_map = [(phases[i] << 16) | (permutations[i] << 8) | clmap[i] for i in range(65536)]
    differences = [i for i in range(65536) if exact_map[i] != npn[i]]
    for i in differences:
        if npn[i] & 255 or exact_map[i] != (npn[i] | (npn[i ^ 0xffff] & 255)):
            raise ValueError(f"Unexpected NPN mapping difference for truth {i:#06x}")
    graphs = culs_subgraphs(culs, offset + 444, sizes, counts, truths)
    abc_counts = [b - a for a, b in zip(first, first[1:])]
    print(f"NPN map differs on {len(differences)} complementary truths")
    print(f"ABC/AIG {sum(abc_counts)} subgraphs across {sum(n > 0 for n in abc_counts)} classes")
    print(f"CULS    {sum(counts)} subgraphs across {sum(n > 0 for n in counts)} classes")
    print(f"Maximum class entries ABC/AIG {max(abc_counts)} vs CULS {max(counts)}")
    print(f"CULS has {sum(not a and b > 0 for a, b in zip(abc_counts, counts))} classes missing from ABC/AIG")
    print(f"Largest reachable CULS subgraph after expansion has {max(len(e) for g in graphs.values() for _, e in g)} ANDs")
    if args.merge_abc:
        abc = abc_subgraphs(aig)
        if len(abc) != len(truths):
            raise ValueError("ABC subgraphs and truth tables have different class counts")
        for cls, equivalents in enumerate(abc):
            if any(truth(edges, root) != truths[cls] for root, edges in equivalents):
                raise ValueError(f"ABC class {cls} contains a subgraph with a mismatched truth table")
            # CULS-only 0x035f variants reduce sharing in zero-gain batches.
            alternatives = () if truths[cls] == 0x035f else graphs[cls]
            graphs[cls] = merge_class(equivalents, alternatives)
        print(f"Merged {sum(map(len, graphs.values()))} subgraphs, maximum {max(map(len, graphs.values()))} per class")
    # Emit offsets separately from edges to match the device library layout.
    class_offsets, edges, records = [], [], []
    for cls in range(222):
        class_offsets.append(len(records))
        for root, graph in graphs[cls]:
            # rwr::kMaxSubgraphNodes is 16. The CULS source converter has a separate limit.
            if len(edges) > 0xffff or len(graph) > 16:
                raise ValueError(f"Packed library limits exceeded in class {cls}: "
                                 f"{len(edges)} edge pairs, {len(graph)} ANDs")
            records.append((root << 24) | (len(graph) << 16) | len(edges))
            edges.extend(a | (b << 8) for a, b in graph)
    class_offsets.append(len(records))
    if not args.merge_abc:
        # The legacy CULS table reserves a final XOR trial on selected shapes.
        xor_class = 180
        index = class_offsets[xor_class + 1]
        for i in range(xor_class + 1, len(class_offsets)):
            class_offsets[i] += 1
        if len(edges) > 0xffff:
            raise ValueError("Packed library edge offset exceeds 16 bits for the XOR trial")
        records.insert(index, (14 << 24) | (3 << 16) | len(edges))
        edges.extend((6 | (8 << 8), 7 | (9 << 8), 11 | (13 << 8)))
    license_text = (args.culs / "LICENSE").read_text().strip()
    digest = sha256(culs_library.read_bytes()).hexdigest()
    abc_notice = ""
    if args.merge_abc:
        start = aig.find("// ABC: System")
        end = aig.find("// Included by", start) if start >= 0 else -1
        if end < 0:
            parser.error("ABC license notice is missing from src/rwr/rwr_lib.inc")
        abc_notice = aig[start:end].rstrip()
    words = class_offsets + records + edges
    args.output.write_text(
        f"// Generated from CULS src/algorithms/rewrite_library.inc (SHA-256 {digest}).\n"
        + (f"// Includes ABC src/rwr/rwr_lib.inc (SHA-256 {sha256(AIG.read_bytes()).hexdigest()}).\n"
           if args.merge_abc else "")
        + "// Regenerate with tools/gen_rwr_lib/gen_culs_depth_library.py"
        + (" --merge-abc" if args.merge_abc else "")
        + ".\n"
        + (abc_notice + "\n" if args.merge_abc else "")
        + f"/*\n{license_text}\n*/\n"
        + f"constexpr std::uint32_t kResidentGraphCount = {len(records)};\n"
        + "#ifdef __CUDACC__\n__device__\n#endif\n"
        + "const std::uint32_t kResidentDeviceGraphs[] = {\n"
        + ",\n".join("    " + ", ".join(hex(v) for v in words[i:i + 12])
                     for i in range(0, len(words), 12))
        + "\n};\n")

if __name__ == "__main__":
    main()
