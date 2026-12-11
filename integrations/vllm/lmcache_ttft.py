import os, sys, time, statistics
os.environ.setdefault('HF_HOME', os.path.expanduser('~/.cache/huggingface'))
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'fork'
os.environ['LMCACHE_DISABLE_BANNER'] = '1'
os.environ['LMCACHE_CONFIG_FILE'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lmcache.yaml')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vllm import LLM, SamplingParams
from vllm.config import KVTransferConfig

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
N = int(os.environ.get('PFKV_TOKENS', '4096'))
UTIL = float(os.environ.get('PFKV_UTIL', '0.50'))
REPEATS = int(os.environ.get('PFKV_REPEATS', '3'))
SP = SamplingParams(max_tokens=1, temperature=0.0)
def connector():
    return KVTransferConfig(kv_connector='LMCacheMPConnector', kv_role='kv_both',
                            kv_connector_module_path='lmcache.integration.vllm.lmcache_mp_connector')

def main():
    prompt = 'hi ' * N
    label = os.environ.get('PFKV_LABEL', 'lmcache')
    llm = LLM(model=MODEL, gpu_memory_utilization=UTIL, max_model_len=N + 512,
              enable_prefix_caching=False, disable_log_stats=True,
              enforce_eager=True, kv_transfer_config=connector())
    llm.generate(['warm'], SamplingParams(max_tokens=1, temperature=0.0))
    # Warm on the *same* prompt once, untimed: this is what fills either cache.
    llm.generate([prompt], SP)
    times, tokens = [], set()
    for _ in range(REPEATS):
        t0 = time.time()
        out = llm.generate([prompt], SP)
        times.append(1000 * (time.time() - t0))
        tokens.add(out[0].outputs[0].token_ids[0])
    print(f'RESULT backend=lmcache tokens={N} util={UTIL} median_ms={statistics.median(times):.1f} '
          f'samples={[round(t,1) for t in times]} first_token={tokens}')

if __name__ == '__main__':
    main()