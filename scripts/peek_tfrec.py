import sys, collections, tensorflow as tf
keys = sys.argv[2].split(',')
c = collections.Counter(); instr = collections.Counter(); n=0
for path in sys.argv[1].split(','):
    for raw in tf.data.TFRecordDataset(path):
        ex = tf.train.Example.FromString(raw.numpy()); f = ex.features.feature
        if n==0: print([k for k in sorted(f.keys()) if 'image' not in k])
        n+=1
        vals=[]
        for k in keys:
            ff=f[k]; v = list(ff.int64_list.value) or list(ff.float_list.value) or [x.decode()[:40] for x in ff.bytes_list.value]
            vals.append(v[0] if v else None)
        c[tuple(vals)] += 1
print("episodes", n); 
for k,v in c.most_common(30): print(v, k)
