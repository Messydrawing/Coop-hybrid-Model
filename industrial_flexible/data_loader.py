import csv
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class Operation:
    machines: List[Tuple[int, int]]  # (machine_id, processing_time)


@dataclass
class Job:
    job_id: int
    operations: List[Operation]


def load_instance(file_path: str) -> List[Job]:
    """Parse a Flexible Job-Shop instance CSV.

    The parser reads the machine index row and then associates processing times
    with these machines for each operation. Only this basic information is
    extracted.
    """
    with open(file_path, "r", encoding="latin-1") as f:
        reader = csv.reader(f, delimiter=";")
        lines = [row for row in reader]

    machine_row = None
    header_row = None
    for i, row in enumerate(lines):
        if row and row[-1] == "Machine":
            raw = [int(x) for x in row[3:-1] if x]
            counts = {}
            machine_row = []
            for m in raw:
                cnt = counts.get(m, 0)
                machine_row.append(m * 100 + cnt)
                counts[m] = cnt + 1
        if row and row[0].startswith("Part Family") and "Operation no" in row[2]:
            header_row = i
            break
    if header_row is None or machine_row is None:
        return []

    jobs: dict[int, List[dict]] = {}
    for row in lines[header_row + 1:]:
        if not row or not row[0]:
            break
        if row[0].startswith("Part Family"):
            break
        try:
            job = int(row[1])
            op = int(row[2])
        except (ValueError, IndexError):
            continue
        pairs = []
        times = row[3 : 3 + len(machine_row)]
        for m, t in zip(machine_row, times):
            if t:
                try:
                    pairs.append((m, int(t)))
                except ValueError:
                    continue
        # remove duplicate machine-time pairs
        seen = set()
        unique_pairs = []
        for p in pairs:
            if p not in seen:
                seen.add(p)
                unique_pairs.append(p)
        pairs = unique_pairs
        jobs.setdefault(job, []).append({"idx": op, "pairs": pairs})

    job_list = []
    for jid, ops in jobs.items():
        ops.sort(key=lambda x: x["idx"])
        job_list.append(Job(jid, [Operation(o["pairs"]) for o in ops]))
    return job_list
