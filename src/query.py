from config import config
import tensorflow as tf
import time
import numpy as np
import argparse
import os, sys
from utils import *
from multiprocessing import Pool
import pdb
sys.path.append('InvertedIndex/')
import scoreAgg
from net import MyModule
from dataPrepare import *
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--topm", default=10, type=int)
parser.add_argument("--mf", default=2, type=int)
parser.add_argument("--gpu", default='0', type=str)
parser.add_argument("--index", default='deep-1b_epc20_K2_B65536_R4', type=str)
# parser.add_argument("--CppInf", default=1, type=bool)
parser.add_argument("--memmap", default=False, type=bool)
parser.add_argument("--rerank", default=True, type=bool)
args = parser.parse_args()

datasetName = args.index.split('_')[0]  
eval_epoch = int(args.index.split('_')[1].split('epc')[1]) 
K = int(args.index.split('_')[2].split('K')[1])  
B = int(args.index.split('_')[3].split('B')[1])
R = int(args.index.split('_')[4].split('R')[1])
feat_dim =  config.DATASET[datasetName]['d']
N = config.DATASET[datasetName]['N'] 
metric = config.DATASET[datasetName]['metric'] 
dtype = config.DATASET[datasetName]['dt'] 
lookups_loc  = "../indices/{}/".format(datasetName) + '/epoch_'+ str(eval_epoch)
model_loc = "../indices/{}/".format(datasetName)
data_loc = "../../data/{}/".format(datasetName)
# Estimate candidate budget (rounded up to nearest 1024), but keep a sane minimum.
estimated = int(2 * R * N * args.topm / (B * max(args.mf, 1)))
buffer = max(1024, ((estimated + 1023) // 1024) * 1024)

batch_size = 32
logfile = '../logs/'+datasetName+'/'+args.index+'query.txt'
output_loc = logfile[:-3]+'npy'

if not args.gpu=='all':
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

############################## load lookups ################################
Model = MyModule(R)
Model.load([model_loc+'/r_'+str(r)+'_epoch_'+str(eval_epoch)+'.npz' for r in range(R)])
print ("model loaded")

inv_lookup = np.zeros(R*N, dtype=np.int32)
counts = np.zeros(R*(B+1), dtype=np.int32)
for r in range(R):
    inv_lookup[r*N: (r +1)*N ] = np.load(lookups_loc+'/class_order_'+str(r)+'.npy')# block size 
    counts[r*(B+1) : (r +1 )*(B+1) ] = np.load(lookups_loc+'/counts_'+str(r)+'.npy')[:B+1] 
inv_lookup = np.ascontiguousarray(inv_lookup, dtype=np.int32) 
counts = np.ascontiguousarray(counts, dtype=np.int32)

fastIv = scoreAgg.PyFastIV(R, N, (B+1), args.mf, args.topm, inv_lookup, counts)
# fastIv.createIndex() # in future load this directly from a binary file. Saved by C++ code
print ("Deserialized")
print(f"[query] dataset={datasetName}, epoch={eval_epoch}, R={R}, B={B}, topm={args.topm}, mf={args.mf}, buffer={buffer}")

################# Data Loader ####################
[queries, neighbors100] = getQueries(datasetName)
queries = queries[:1000,:]
print("queries loaded ", queries.shape)
queries = tf.data.Dataset.from_tensor_slices(queries)
queries = queries.batch(batch_size = batch_size)
iterator = iter(queries)

if args.rerank:
    datapath = data_loc
    dataset_full = getFulldata(datasetName, datapath)
    if dataset_full is None:
        raise RuntimeError("Unable to load full data for {} from {}".format(datasetName, datapath))
    dataset = dataset_full
    if metric=="L2":
        norms= np.load(data_loc +"norms.npy")
    if metric =="cosine":
        norms= np.load(data_loc +"norms.npy")
        dataset = dataset/(norms[:,None])
    print ("dense vectors loaded")
# to check these
count = 0
score_sum = [0.0,0.0,0.0]
output = -1* np.ones([10000,10])
#########################################

# p = Pool(config.n_cores)
fw = open(logfile, 'a', encoding='utf-8') # log file
bthN = 0
begin_time = time.time()

# p = Pool(Parts)
Inf = 0
RetRank = 0

processed = 0
try:
    while True:
        x_batch = next(iterator)
        x_batch = tf.cast(x_batch, tf.float32).numpy()
        t1 = time.time()
        top_buckets_ = Model(x_batch, args.topm)
        top_buckets_ = np.transpose(np.array(top_buckets_), (1, 0, 2))

        t2 = time.time()
        Inf += (t2 - t1)
        for i in range(top_buckets_.shape[0]):
            candid = np.empty(buffer, dtype='int32')
            candSize = np.empty(1, dtype='int32')
            fastIv.FC(np.ascontiguousarray(top_buckets_[i], dtype=np.int32).reshape(-1), buffer, candid, candSize)
            candidates = candid[0:candSize[0]]

            score_sum[1] += len(candidates)
            if args.rerank:
                if metric == "IP":
                    dists = np.dot(dataset[candidates], x_batch[i])
                elif metric == "L2":
                    dists = 2*np.dot(dataset[candidates], x_batch[i]) - norms[candidates]
                else:  # cosine
                    dists = np.dot(dataset[candidates], x_batch[i])
                if len(dists) <= 10:
                    output[bthN*batch_size + i, :len(dists)] = candidates
                else:
                    top_cands = np.argpartition(dists, -10)[-10:]
                    output[bthN*batch_size + i, :10] = candidates[top_cands]
                    candidates = candidates[top_cands]

            score_sum[0] += len(np.intersect1d(candidates, neighbors100[bthN*batch_size + i, :10])) / 10.0

        processed += top_buckets_.shape[0]
        t3 = time.time()
        RetRank += t3 - t2
        bthN += 1
        print(bthN)
except (StopIteration, tf.errors.OutOfRangeError):
    pass

if processed == 0:
    raise RuntimeError("No queries processed; check dataset inputs")

overall_recall = score_sum[0] / processed
avg_candidates = score_sum[1] / processed
inf_per_point = Inf / processed
retrank_per_point = RetRank / processed
report_time = (Inf/32.0 + RetRank/4.0) / processed

print(" topm: ", args.topm, " mf: ", args.mf)
print("overall Recall:", overall_recall)
print("Avg can. size:", avg_candidates)
print("Inf per point: ", inf_per_point)
print("Ret+rank per point: ", retrank_per_point)
print("per point to report: ", report_time)

print(" topm: ", args.topm, " mf: ", args.mf, file=fw)
print("overall Recall:", overall_recall, file=fw)
print("Avg can. size:", avg_candidates, file=fw)
print("Inf per point: ", inf_per_point, file=fw)
print("Ret+rank  per point: ", retrank_per_point, file=fw)
print("per point to report: ", report_time, file=fw)
np.save(output_loc, output)

# p.close()

