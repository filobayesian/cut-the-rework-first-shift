"""A local /v1/completions endpoint for reproducing our Mac runs without vLLM."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from threading import Thread

from accounting import ROOT


@contextmanager
def serve(adapter, device="mps", precision="bfloat16", merge=True):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    base = ROOT / ".local/qwen"
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    net = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32,
                                               attn_implementation="sdpa", local_files_only=True)
    if adapter:
        net = PeftModel.from_pretrained(net, adapter, local_files_only=True)
        if merge:
            net = net.merge_and_unload()
    net = net.to(device=device, dtype=getattr(torch, precision)).eval()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        @torch.inference_mode()
        def do_POST(self):
            if self.path != "/v1/completions":
                return self.send_error(404)
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if (data["temperature"] != 0 or not 1 <= data["max_tokens"] <= 26
                    or data["repetition_penalty"] != 1 or data["add_special_tokens"]):
                return self.send_error(400)
            ids = tok(data["prompt"], return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            n = ids.shape[1]
            for _ in range(data["max_tokens"]):
                logits = net(input_ids=ids, use_cache=False, logits_to_keep=1).logits
                token = logits[:, -1, :].argmax(-1, keepdim=True)
                ids = torch.cat([ids, token], dim=1)
                if token.item() in (tok.eos_token_id, tok.pad_token_id):
                    break
            text = tok.decode(ids[0, n:].tolist(), skip_special_tokens=True)
            total = ids.shape[1]
            body = json.dumps({"choices": [{"text": text}], "usage": {
                "prompt_tokens": n, "completion_tokens": total - n, "total_tokens": total}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1"
        finally:
            server.shutdown()
            thread.join()
