"""Download the third-party input data that this repository deliberately does not redistribute.

The per-run results of the start paper (R. Fischer, "Ground-truthing AI energy consumption") are published in
https://github.com/raphischer/ai-energy-validation. That repository carries a copyright notice but no open licence,
so the files are fetched from there at a fixed commit and checked against SHA-256 checksums instead of being copied here.

Run once before scripts 02, 06 and 07:  python3 00_fetch_data.py
Files that are already present with the right checksum are left alone. The script stops with an error if a download
does not match its checksum.
"""
import hashlib, os, sys, urllib.request

REPO = "raphischer/ai-energy-validation"
COMMIT = "e9bb6bc112096e960ad3516925645c64faccdedf"      # state of the repository on 14 Dec 2026 (default branch)
HERE = os.path.dirname(os.path.abspath(__file__))
# path in the upstream repository -> (local path below analysis/, SHA-256)
FILES = {
    "results/imagenet_2026-05-12_14-37-36.csv": ("data/imagenet_2026-05-12_14-37-36.csv", "c078114510d089a6bc300329882ae80145f06a56ef9d2bdf32da14bfb1017e4e"),
    "results/imagenet_2026-05-12_19-43-47.csv": ("data/imagenet_2026-05-12_19-43-47.csv", "7ab9e8e02e7ff203e943248c109d97c70b1eb9ed209f0e9007675b94d9a609ef"),
    "results/imagenet_2026-05-13_00-48-07.csv": ("data/imagenet_2026-05-13_00-48-07.csv", "2112388085aff43d2ba7bb852225cc638733c96e17bd0b1df08bb87525d4674b"),
    "results/ollama_2026-05-13_12-34-19.csv": ("data/ollama_2026-05-13_12-34-19.csv", "af61a24d29030fefbfd7aa40848b82f236d2fdf53c9a1dfc86d678c96fe32d55"),
    "results/ollama_2026-05-13_23-04-40.csv": ("data/ollama_2026-05-13_23-04-40.csv", "3eacedea97b91f80046d2b526ef69d291bf4054c5517fb54a6d7dad4e3fe4146"),
    "results/ollama_2026-05-14_09-37-59.csv": ("data/ollama_2026-05-14_09-37-59.csv", "e58391f11c7e2eae2d48a0967bbe5f756ff6ad71e14ad71024f895d551049ccd"),
    "results/old_logs/imagenet_120_2025-09-12_09-25-19.csv": ("data/old_logs/imagenet_120_2025-09-12_09-25-19.csv", "2c8eab21eb496e3cd0431f0163533077336ca15ee1988881e08523e049d5f888"),
    "results/old_logs/imagenet_120_2025-09-12_09-25-19_image_analysis.csv": ("data/old_logs/imagenet_120_2025-09-12_09-25-19_image_analysis.csv", "ad19b8c22e17b335f1d028151a01358ac2ee8e29ad83b6dd20f06c801fa091eb"),
    "results/old_logs/imagenet_120_2025-09-17_03-24-31.csv": ("data/old_logs/imagenet_120_2025-09-17_03-24-31.csv", "5bd8a34c4d9280101efe85dbaac803729fb86ca36886097fb21df046f9f39ff0"),
    "results/old_logs/imagenet_120_2025-09-17_03-24-31_image_analysis.csv": ("data/old_logs/imagenet_120_2025-09-17_03-24-31_image_analysis.csv", "3b94891754e5a975da41f9891633372647518afc66c5d3b5aa07373a490338c4"),
    "results/old_logs/imagenet_120_2025-09-18_20-51-17.csv": ("data/old_logs/imagenet_120_2025-09-18_20-51-17.csv", "0cfa3e9db6a45674fa4669b5708b0d2a2967d1a6f9c87d3a19cccf3d0c095121"),
    "results/old_logs/imagenet_120_2025-09-18_20-51-17_image_analysis.csv": ("data/old_logs/imagenet_120_2025-09-18_20-51-17_image_analysis.csv", "dc9043144db25dc732717a471b33cc2e9506d61b9206efa99c8c2d41a0855c1b"),
    "results/old_logs/ollama_900_2025-09-12_15-10-06.csv": ("data/old_logs/ollama_900_2025-09-12_15-10-06.csv", "dba513477a9c2f85125f79f7e96f83f70082b59bc3f93d3053e5018b87af7199"),
    "results/old_logs/ollama_900_2025-09-12_15-10-06_image_analysis.csv": ("data/old_logs/ollama_900_2025-09-12_15-10-06_image_analysis.csv", "c8f08a65ca83520f714451695f2ceb876402e795dd041076a060bb5ca01d6e16"),
    "results/old_logs/ollama_900_2025-09-16_16-25-17.csv": ("data/old_logs/ollama_900_2025-09-16_16-25-17.csv", "6552890b0f85507b80f3980ba3f1f3c47fe098cd2ca90c97831474aa72014262"),
    "results/old_logs/ollama_900_2025-09-16_16-25-17_image_analysis.csv": ("data/old_logs/ollama_900_2025-09-16_16-25-17_image_analysis.csv", "a67a633b3fcb836783bc46f3ef3250f9b565ea217dcfa8d934bcef1a4f920942"),
    "results/old_logs/ollama_900_2025-09-18_09-52-13.csv": ("data/old_logs/ollama_900_2025-09-18_09-52-13.csv", "c0520198d049bca89a92fbfdd8944f43239c113829254220e50e8053f627586c"),
    "results/old_logs/ollama_900_2025-09-18_09-52-13_image_analysis.csv": ("data/old_logs/ollama_900_2025-09-18_09-52-13_image_analysis.csv", "9de2953dc8b90164421193798efef2adf339ac6f68a00ae83a747e30eb3c19ea"),
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def main():
    bad = 0
    for remote, (local, digest) in FILES.items():
        dest = os.path.join(HERE, local)
        if os.path.exists(dest) and sha256(open(dest, "rb").read()) == digest:
            print("ok      ", local)
            continue
        url = "https://raw.githubusercontent.com/%s/%s/%s" % (REPO, COMMIT, remote)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (reproduction of a seminar paper)"})
        data = urllib.request.urlopen(req, timeout=120).read()
        if sha256(data) != digest:
            print("MISMATCH", local, "(upstream file differs from the version used in the paper)")
            bad += 1
            continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        open(dest, "wb").write(data)
        print("fetched ", local)
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
