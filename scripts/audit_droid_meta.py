"""Audit DROID raw metadata: count failure labels, instruction quality, lengths."""
import json, glob, sys, collections, os
d = sys.argv[1]
rows = []
for p in glob.glob(os.path.join(d, '*.json')):
    m = json.load(open(p))
    rows.append(m)
print("n metadata files:", len(rows))
print("success field:", collections.Counter(r.get('success') for r in rows))
print("path says failure:", sum('failure/' in r.get('hdf5_path','') for r in rows))
print("labs:", collections.Counter(r['lab'] for r in rows).most_common())
tasks = collections.Counter((r.get('current_task') or '').strip() for r in rows)
print("distinct tasks:", len(tasks))
for t,c in tasks.most_common(15): print(f"  {c:5d}  {t[:90]!r}")
generic = [r for r in rows if 'anything you like' in (r.get('current_task') or '').lower() or not (r.get('current_task') or '').strip()]
print("generic/empty instruction:", len(generic))
L = sorted(r.get('trajectory_length',0) for r in rows); print("traj len p10/50/90:", L[len(L)//10], L[len(L)//2], L[9*len(L)//10])
