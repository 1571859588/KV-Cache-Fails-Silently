#!/usr/bin/env python3
"""Call modelbest gpt-image-2.5-sunburst to render a Sivia production prompt.

Usage:
  python3 sivia_imagegen.py <prompt.txt> <out.png> [size] [model]
Endpoint is the local tunnel (127.0.0.1:18864 -> modelbest). Requests
b64_json so no external image URL download is needed.
"""
import sys
import json
import base64
import subprocess

ENDPOINT = "https://127.0.0.1:18864/v1/images/generations"
KEY = "sk-4b6abb35fd08a3f00ba071096cfdd22c"


def main():
    prompt_path = sys.argv[1]
    out_path = sys.argv[2]
    size = sys.argv[3] if len(sys.argv) > 3 else "1536x1024"
    model = sys.argv[4] if len(sys.argv) > 4 else "gpt-image-2.5-sunburst"
    prompt = open(prompt_path, encoding="utf-8").read()
    payload = json.dumps({"model": model, "prompt": prompt, "size": size,
                          "n": 1, "response_format": "b64_json"})
    open("/tmp/sivia_payload.json", "w").write(payload)
    r = subprocess.run(
        ["curl", "-sk", "--noproxy", "*", "--max-time", "300", ENDPOINT,
         "-H", f"Authorization: Bearer {KEY}",
         "-H", "content-type: application/json",
         "--data-binary", "@/tmp/sivia_payload.json",
         "-o", "/tmp/sivia_resp.json", "-w", "%{http_code}"],
        capture_output=True, text=True)
    print("HTTP", r.stdout.strip(), r.stderr[-100:])
    j = json.load(open("/tmp/sivia_resp.json"))
    if "error" in j:
        print("ERROR", str(j["error"])[:400])
        sys.exit(1)
    b = base64.b64decode(j["data"][0]["b64_json"])
    open(out_path, "wb").write(b)
    print("SAVED", out_path, len(b), "bytes")


if __name__ == "__main__":
    main()
