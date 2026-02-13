"""
python main_gr.py --config configs/config-schnell-1-RTX6000ADA.json
python main.py --config-path configs/config-schnell-1-RTX6000ADA.json --port 8088 --host 0.0.0.0
"""

import io

import requests

prompt = "a beautiful asian woman in traditional clothing with golden hairpin and blue eyes, wearing a red kimono with dragon patterns"
res = requests.post(
    "http://localhost:8088/generate",
    json={
        "width": 1024,
        "height": 720,
        "num_steps": 20,
        "guidance": 4,
        "prompt": prompt,
    },
    stream=True,
)

with open(f"output.jpg", "wb") as f:
    f.write(io.BytesIO(res.content).read())
