import sys, tensorflow as tf
from array_record.python.array_record_module import ArrayRecordReader as ArrayReader
r = ArrayReader(sys.argv[1], "readahead_buffer_size:0"); n = r.num_records(); print("records", n)
recs = r.read(list(range(n)))
import collections
c = collections.Counter(); instr = collections.Counter()
for b in recs:
    ex = tf.train.Example.FromString(b)
    f = ex.features.feature
    if c.total()==0: print(sorted(f.keys()))
    succ = f['steps/observation/episode_success'].float_list.value
    ins = f['steps/observation/natural_language_instruction'].bytes_list.value
    auto = f['steps/observation/present/autonomous'].int64_list.value
    interv = f['steps/observation/present/intervention'].int64_list.value
    c[(succ[0] if succ else None, int(max(auto) if auto else -1), int(max(interv) if interv else -1))] += 1
    instr[ins[0].decode() if ins else None] += 1
print(c); print(instr.most_common(10))
