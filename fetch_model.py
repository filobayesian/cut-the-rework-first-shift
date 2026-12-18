"""Download the pinned base into the ignored local cache."""
import hashlib
from pathlib import Path
import shutil
import urllib.request

from accounting import MODEL, ROOT

REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
SHA256 = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"


def main():
    folder = ROOT / ".local/qwen"
    folder.mkdir(exist_ok=True, parents=True)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json",
                 "merges.txt", "vocab.json", "LICENSE", "model.safetensors"):
        dest = folder / name
        if not dest.exists():
            tmp = dest.with_suffix(".part")
            url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
            with urllib.request.urlopen(url, timeout=120) as src, tmp.open("wb") as out:
                shutil.copyfileobj(src, out)
            tmp.replace(dest)
    with (folder / "model.safetensors").open("rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
        if digest.hexdigest() != SHA256:
            raise ValueError("Base weights failed SHA256 validation")
    print("Verified", MODEL, REVISION)


if __name__ == "__main__":
    main()
