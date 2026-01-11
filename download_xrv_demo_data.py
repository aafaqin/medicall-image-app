import os, re, csv, zipfile, shutil, random, io
from pathlib import Path
import requests

OUT_ROOT = Path("xrv_demo_data")
SANITY_DIR = Path("xrv_demo_sanity")
N_PER_CLASS = 10
SEED = 42

COVID_REPO_ZIP = "https://github.com/ieee8023/covid-chestxray-dataset/archive/refs/heads/master.zip"  # :contentReference[oaicite:6]{index=6}
NLM_SHENZHEN_ZIP = "https://openi.nlm.nih.gov/imgs/collections/ChinaSet_AllFiles.zip"               # :contentReference[oaicite:7]{index=7}
NLM_MONTGOMERY_ZIP = "https://openi.nlm.nih.gov/imgs/collections/NLM-MontgomeryCXRSet.zip"          # :contentReference[oaicite:8]{index=8}

def dl(url: str, dst: Path, chunk=1<<20):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        return
    print(f"Downloading: {url}\n -> {dst}")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dst, "wb") as f:
            for b in r.iter_content(chunk_size=chunk):
                if b:
                    f.write(b)

def unzip(zip_path: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(out_dir)

def safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)

def pick(lst, n):
    if len(lst) < n:
        raise RuntimeError(f"Not enough items to pick {n} from list of {len(lst)}")
    return random.sample(lst, n)

def collect_covid_images(covid_root: Path):
    """
    Use metadata.csv from covid-chestxray-dataset to select labeled images.
    We'll try: COVID-19 and SARS. If SARS is scarce, fallback to 'pneumonia' (non-COVID).
    """
    # repo layout: covid-chestxray-dataset-master/metadata.csv and /images/
    meta = None
    images_dir = None
    for p in covid_root.rglob("metadata.csv"):
        meta = p
        break
    for p in covid_root.rglob("images"):
        if p.is_dir():
            images_dir = p
            break
    if meta is None or images_dir is None:
        raise RuntimeError("Could not find metadata.csv or images/ in COVID repo extract.")

    rows = []
    with open(meta, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            fname = r.get("filename") or r.get("file") or r.get("image")
            finding = (r.get("finding") or r.get("label") or "").strip()
            view = (r.get("view") or "").strip()
            modality = (r.get("modality") or "").strip()
            if not fname or not finding:
                continue
            # focus on X-ray
            if modality and "x-ray" not in modality.lower() and "xray" not in modality.lower():
                continue
            # keep AP/PA; if missing, keep anyway
            if view and view not in ["PA", "AP", "AP Supine", "AP semi erect", "AP erect"]:
                pass
            img_path = images_dir / fname
            if img_path.exists():
                rows.append((finding, img_path))

    # buckets
    covid = [p for (f, p) in rows if "COVID-19" in f]
    sars  = [p for (f, p) in rows if "SARS" in f]
    other_pna = [p for (f, p) in rows if ("pneumonia" in f.lower() or "ARDS" in f)]

    if len(covid) < N_PER_CLASS:
        raise RuntimeError(f"Not enough COVID-19 images found: {len(covid)}")

    # choose second class
    second_class_name = "SARS"
    second = sars
    if len(second) < N_PER_CLASS:
        second_class_name = "PNEUMONIA_OTHER"
        second = other_pna
    if len(second) < N_PER_CLASS:
        raise RuntimeError(f"Not enough second-class images (SARS/other pneumonia). SARS={len(sars)}, other={len(other_pna)}")

    return {
        "COVID-19": pick(covid, N_PER_CLASS),
        second_class_name: pick(second, N_PER_CLASS),
    }

def label_from_tb_filename(p: Path):
    # Many files end with _0.png (Normal) or _1.png (TB)
    m = re.search(r"_([01])\.(png|jpg|jpeg)$", p.name.lower())
    if not m:
        return None
    return "TB" if m.group(1) == "1" else "NORMAL"

def collect_tb_images(tb_root: Path):
    # Shenzhen zip contains CXR_png/
    # Montgomery zip contains MontgomerySet/CXR_png/
    imgs = list(tb_root.rglob("*.png")) + list(tb_root.rglob("*.jpg")) + list(tb_root.rglob("*.jpeg"))
    labeled = []
    for p in imgs:
        lab = label_from_tb_filename(p)
        if lab is not None:
            labeled.append((lab, p))

    tb = [p for (lab, p) in labeled if lab == "TB"]
    normal = [p for (lab, p) in labeled if lab == "NORMAL"]
    if len(tb) < N_PER_CLASS or len(normal) < N_PER_CLASS:
        raise RuntimeError(f"TB dataset too small for requested picks. TB={len(tb)} NORMAL={len(normal)}")

    return {"TB": pick(tb, N_PER_CLASS), "NORMAL": pick(normal, N_PER_CLASS)}

def build_sanity_pack(items, out_dir: Path, src_tag: str, start_idx: int, manifest_rows):
    out_dir.mkdir(parents=True, exist_ok=True)
    idx = start_idx
    for expected_label, paths in items.items():
        for p in paths:
            ext = p.suffix.lower() if p.suffix else ".png"
            out_name = f"{idx:03d}__EXPECTED_{safe(expected_label)}__SRC_{safe(src_tag)}__ID_{safe(p.name)}{ext}"
            out_path = out_dir / out_name
            shutil.copy2(p, out_path)
            manifest_rows.append({
                "index": idx,
                "expected": expected_label,
                "source": src_tag,
                "orig_path": str(p),
                "filename": out_name,
            })
            idx += 1
    return idx

def main():
    random.seed(SEED)
    OUT_ROOT.mkdir(exist_ok=True)
    SANITY_DIR.mkdir(exist_ok=True)

    # ---- Download + extract COVID repo ----
    covid_zip = OUT_ROOT / "covid_repo.zip"
    covid_dir = OUT_ROOT / "covid_repo"
    dl(COVID_REPO_ZIP, covid_zip)
    if not covid_dir.exists():
        unzip(covid_zip, covid_dir)

    # ---- Download + extract NLM TB zips ----
    tb_sh_zip = OUT_ROOT / "tb_shenzhen.zip"
    tb_mc_zip = OUT_ROOT / "tb_montgomery.zip"
    tb_sh_dir = OUT_ROOT / "tb_shenzhen"
    tb_mc_dir = OUT_ROOT / "tb_montgomery"
    dl(NLM_SHENZHEN_ZIP, tb_sh_zip)
    dl(NLM_MONTGOMERY_ZIP, tb_mc_zip)
    if not tb_sh_dir.exists():
        unzip(tb_sh_zip, tb_sh_dir)
    if not tb_mc_dir.exists():
        unzip(tb_mc_zip, tb_mc_dir)

    # ---- Select labeled images ----
    covid_items = collect_covid_images(covid_dir)
    sh_items = collect_tb_images(tb_sh_dir)
    mc_items = collect_tb_images(tb_mc_dir)

    # ---- Build combined sanity pack ----
    manifest = []
    idx = 0
    idx = build_sanity_pack(covid_items, SANITY_DIR, "COVID19_Dataset_ieee8023", idx, manifest)
    idx = build_sanity_pack(sh_items, SANITY_DIR, "NLMTB_Shenzhen", idx, manifest)
    idx = build_sanity_pack(mc_items, SANITY_DIR, "NLMTB_Montgomery", idx, manifest)

    # ---- Save manifest ----
    import pandas as pd
    df = pd.DataFrame(manifest).sort_values("index")
    df.to_csv(SANITY_DIR / "samples.csv", index=False)
    print(f"\n✅ Done. Wrote {len(df)} images to {SANITY_DIR}/ and {SANITY_DIR}/samples.csv")
    print(df["expected"].value_counts())

if __name__ == "__main__":
    main()
