import os, sys, time, statistics
os.environ.setdefault('HF_HOME', os.path.expanduser('~/.cache/huggingface'))
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'fork'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vllm import LLM, SamplingParams
from vllm.config import KVTransferConfig

def main():
    N = int(os.environ.get('PFKV_TOKENS', '4096'))
    UTIL = float(os.environ.get('PFKV_UTIL', '0.30'))
    BATCH = int(os.environ.get('PFKV_BATCH', '4'))
    REPEATS = int(os.environ.get('PFKV_REPEATS', '3'))
    use_connector = os.environ.get('PFKV_CONNECTOR', '1') == '1'
    kv = None
    if use_connector:
        kv = KVTransferConfig(kv_connector='PagedFlashKVConnector', kv_role='kv_both',
                              kv_connector_module_path='pfkv_connector')
    llm = LLM(model='Qwen/Qwen2.5-0.5B-Instruct', gpu_memory_utilization=UTIL,
              max_model_len=N + 512, enable_prefix_caching=False,
              disable_log_stats=True, enforce_eager=True, kv_transfer_config=kv)
    prompt = 'hi ' * N
    sp = SamplingParams(max_tokens=1, temperature=0.0)
    llm.generate([prompt], sp)
    walls, single = [], []
    firsts = set()
    for _ in range(REPEATS):
        t0 = time.time()
        outs = llm.generate([prompt] * BATCH, sp)
        walls.append(time.time() - t0)
        for o in outs:
            firsts.add(o.outputs[0].token_ids[0])
        t0 = time.time()
        llm.generate([prompt], sp)
        single.append(time.time() - t0)
    label = 'recompute' if not use_connector else ('async' if os.environ.get('PFKV_ASYNC','0')=='1' else 'sync')
    wb = statistics.median(walls)
    print(f'RESULT backend={label} tokens={N} batch={BATCH} '
          f'batch_wall_ms={1000*wb:.1f} req_per_s={BATCH/wb:.2f} '
          f'single_ms={1000*statistics.median(single):.1f} first_tokens={firsts}')

if __name__ == '__main__':
    main()