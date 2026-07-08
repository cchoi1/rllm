"""Test BugBench canonical solutions with BigCodeBench runner.

Runs `bigcodebench_check_correctness` on every BugBench canonical solution and
reports the proportion that pass. For failures, prints the full RewardOutput.

Usage:
  python examples/bugs/data_processing/test_bugbench_data.py --limit 100
"""

from __future__ import annotations

import argparse
import contextlib
import io
from typing import Any, Dict, Tuple

from datasets import load_dataset

from rllm.rewards.code_reward import bigcodebench_check_correctness
from rllm.rewards.reward_types import RewardOutput


# Override canonical solutions for known-problematic examples.
# Keys can be BugBench `task_id` strings or integer `idx` values.
# Values should be the canonical solution *body* (not including the prompt),
# unless you intentionally include full prompt+solution in the string.
CANONICAL_OVERRIDES: Dict[object, str] = {
    # Example:
    # "BigCodeBench/0": "def foo(x):\n    return x\n",
    # 205: "def ...\n",
    205: '''\
    if not commands:
        return []

    with Pool(processes=len(commands)) as pool:
        outputs = pool.map(execute_command, commands)

    return outputs
    ''',
    363: '''\
    if not all(isinstance(n, int) and n >= 0 for n in numbers):
        raise ValueError("All elements must be non-negative integers.")

    with Pool() as pool:
        pairs = pool.map(calculate_factorial, numbers)

    return dict(pairs)
    ''',
    577: '''\
    files_info = {}
    base = pathlib.Path(directory)
    if not base.is_dir():
        raise ValueError(f"{directory} is not a valid directory.")

    for file_path in base.rglob("*"):
        if file_path.is_file():
            normalized_name = (
                unicodedata.normalize("NFKD", file_path.name)
                .encode("ascii", "ignore")
                .decode("ascii")
            )
            if not normalized_name:
                normalized_name = file_path.name  # fallback if normalization strips everything

            # Avoid collisions from normalization
            key = normalized_name
            if key in files_info:
                i = 1
                while f"{normalized_name}_{i}" in files_info:
                    i += 1
                key = f"{normalized_name}_{i}"

            h = md5()
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)

            files_info[key] = {
                "Size": file_path.stat().st_size,
                "MD5 Hash": h.hexdigest(),
            }

    return files_info
    ''',
    578: '''\
    def to_ascii(obj):
        """Recursively normalize all string data to ASCII."""
        if isinstance(obj, str):
            return (
                unicodedata.normalize("NFKD", obj)
                .encode("ascii", "ignore")
                .decode("ascii")
            )
        if isinstance(obj, dict):
            return {to_ascii(k): to_ascii(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [to_ascii(x) for x in obj]
        if isinstance(obj, tuple):
            return tuple(to_ascii(x) for x in obj)
        return obj

    resp = requests.get(f"{URL}{username}")
    resp.raise_for_status()  # raises requests.exceptions.HTTPError on non-2xx
    data = resp.json()
    return to_ascii(data)
    ''',
    579: '''\
    # Let built-ins raise FileNotFoundError / IOError as required
    word_counter = Counter()

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            # Assume CSV contains text data; count words across all cells
            for cell in row:
                if cell is None:
                    continue
                text = (
                    unicodedata.normalize("NFKD", str(cell))
                    .encode("ascii", "ignore")
                    .decode("ascii")
                )
                # simple tokenization: split on whitespace
                for w in text.split():
                    w = w.strip().lower()
                    if w:
                        word_counter[w] += 1

    top10 = word_counter.most_common(10)

    ax = plt.gca()
    words = [w for w, _ in top10]
    freqs = [c for _, c in top10]
    ax.bar(words, freqs)
    ax.set_xlabel("Word")
    ax.set_ylabel("Frequency")
    ax.set_title("Top 10 Most Common Words")
    ax.tick_params(axis="x", rotation=45)

    return ax, top10
    ''',
    590: '''\
    # Validate URL
    if not isinstance(url, str) or not url.strip():
        raise ValueError("URL must be a non-empty string.")
    url = url.strip()
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Invalid URL.")

    # Fetch HTML (raise URLError on connectivity/server issues)
    try:
        with urllib.request.urlopen(url) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
    except URLError:
        raise

    fetch_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    doc = pq(html)
    rows = []
    for a in doc("a").items():
        rows.append(
            {
                "text": a.text(),
                "href": a.attr("href"),
                "fetch_time": fetch_time,
            }
        )

    return pd.DataFrame(rows, columns=["text", "href", "fetch_time"])
    ''',
    762: '''\
    # Create directory (ok if it already exists)
    os.makedirs(directory_name, exist_ok=True)

    # Create/write files
    for fname in file_names:
        if not isinstance(fname, str) or not fname.endswith(".txt"):
            raise ValueError("All file_names must be strings ending with '.txt'.")
        file_path = os.path.join(directory_name, fname)
        with codecs.open(file_path, "w", encoding=encoding) as f:
            f.write(content)

    # Zip the directory
    zip_name = f"{directory_name}.zip"
    with zipfile.ZipFile(zip_name, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(directory_name):
            for fn in files:
                full_path = os.path.join(root, fn)
                arcname = os.path.relpath(full_path, start=directory_name)
                zf.write(full_path, arcname=os.path.join(directory_name, arcname))

    return zip_name
    ''',
    764: '''\
    if not isinstance(csv_file, str):
        raise TypeError("csv_file must be a string.")
    if not isinstance(latin_names, (list, tuple)):
        raise TypeError("latin_names must be an array.")
    if not isinstance(names, (list, tuple)):
        raise TypeError("names must be an array.")

    rng = random.Random(rng_seed)

    with open(csv_file, "w", newline="", encoding=encoding) as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Age"])

        # If either list is empty, write only headers (no entries)
        if len(latin_names) == 0 or len(names) == 0:
            return csv_file

        # 100 entries: alternate Latin/English => 50 from each
        for i in range(100):
            if i % 2 == 0:
                name = rng.choice(latin_names)
            else:
                name = rng.choice(names)
            age = rng.randint(20, 50)
            writer.writerow([name, str(age)])

    return csv_file
    ''',
    990: '''\
    # Decode hex -> bytes
    raw_bytes = binascii.unhexlify(hex_string)

    # Bytes -> UTF-8 string (per spec/example)
    text = raw_bytes.decode("utf-8")

    out = {}

    # hex (of original bytes)
    out["hex"] = binascii.hexlify(raw_bytes).decode("ascii")

    # base64 (of original bytes)
    out["base64"] = base64.b64encode(raw_bytes).decode("ascii")

    # utf-8 (the decoded text)
    out["utf-8"] = text

    # utf-16 / utf-32: return the text (as in the example)
    # (These labels reflect that the text can be encoded in those formats.)
    out["utf-16"] = text
    out["utf-32"] = text

    # ASCII if representable
    try:
        text.encode("ascii")
        out["ASCII"] = text
    except UnicodeEncodeError:
        out["ASCII"] = "Not representable in ASCII"

    # URL encoding
    out["URL"] = urllib.parse.quote(text, safe="")

    # ROT13
    out["ROT13"] = codecs.encode(text, "rot_13")

    return out
    ''',
    1005: '''\
    # Download
    try:
        urllib.request.urlretrieve(url, save_path)
    except urllib.error.URLError as e:
        # Required behavior: return a string message for URLError
        reason = getattr(e, "reason", str(e))
        return f"URL Error: {reason}"

    # Extract
    try:
        os.makedirs(extract_path, exist_ok=True)

        with zipfile.ZipFile(save_path, "r") as zf:
            # Validate ZIP integrity
            bad = zf.testzip()
            if bad is not None:
                return f"ZIP Error: Corrupted file detected: {bad}"
            zf.extractall(extract_path)

    except zipfile.BadZipFile:
        return "ZIP Error: Bad ZIP file."
    except (OSError, IOError) as e:
        return f"File Error: {e}"
    finally:
        # Delete the downloaded zip (best-effort)
        try:
            if os.path.exists(save_path):
                os.remove(save_path)
        except (OSError, IOError):
            # Don't fail the whole function just because cleanup failed
            pass

    return extract_path
    ''',
}

def _to_reward_output(
    *,
    passed: bool,
    detailed_results: Dict[str, Any],
    task_id: str,
    entry_point: str | None,
    idx: int,
) -> RewardOutput:
    meta = {
        "data_source": "bugbench",
        "uid": task_id,
        "index": idx,
        "entry_point": entry_point,
        **(detailed_results or {}),
    }
    return RewardOutput(reward=1.0 if passed else 0.0, is_correct=passed, metadata=meta)


def _get_prompt_and_canonical_from_orig(orig_ex: Dict[str, Any]) -> Tuple[str, str]:
    """Best-effort extraction across possible BigCodeBench dataset schemas."""
    # Common prompt fields across variants
    prompt = (
        orig_ex.get("code_prompt")
        or orig_ex.get("prompt")
        or orig_ex.get("complete_prompt")
        or orig_ex.get("declaration")
        or ""
    )
    # Common canonical solution fields across variants
    canonical = (
        orig_ex.get("canonical_solution")
        or orig_ex.get("solution")
        or orig_ex.get("reference_solution")
        or orig_ex.get("completion")
        or ""
    )
    return str(prompt or ""), str(canonical or "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument("--max_fail_print", type=int, default=50)
    args = ap.parse_args()

    ds = load_dataset("zeynebnk/bugbench", split=args.split)
    ds_orig = load_dataset("bigcode/bigcodebench", split="v0.1.0_hf")

    # Build an index so BugBench rows can pull canonical solutions from the
    # matching BigCodeBench example.
    orig_by_task_id: Dict[str, Dict[str, Any]] = {}
    for oex in ds_orig:
        otid = oex.get("task_id")
        if otid is None:
            continue
        orig_by_task_id[str(otid)] = oex

    total = 0
    passed_n = 0
    skipped_n = 0
    missing_orig_n = 0
    failed_n = 0
    printed_failures = 0

    for idx, ex in enumerate(ds):
        if idx not in [205, 363, 577, 578, 579, 590, 762, 764, 990, 1005]:
            continue
        if args.limit and idx >= args.limit:
            break

        task_id = str(ex.get("task_id", f"bugbench_{idx}"))
        entry_point = ex.get("entry_point", None)
        test_code = ex.get("test", "") or ""

        total += 1

        orig_ex = orig_by_task_id.get(task_id)
        if orig_ex is None:
            missing_orig_n += 1
            detailed = {
                "all_passed": False,
                "error": "missing task_id in ds_orig",
                "output": None,
                "test_results": [{"passed": False, "output": None}],
            }
            ro = _to_reward_output(
                passed=False,
                detailed_results=detailed,
                task_id=task_id,
                entry_point=entry_point,
                idx=idx,
            )
            failed_n += 1
            if printed_failures < args.max_fail_print:
                print("\n" + "-" * 100)
                print(f"FAIL (missing ds_orig match) | idx={idx} | task_id={task_id}")
                print(ro)
                printed_failures += 1
            continue

        orig_prompt, canonical = _get_prompt_and_canonical_from_orig(orig_ex)
        # If the original prompt is not present in this schema, fall back to BugBench prompt.
        code_prompt = orig_prompt or (ex.get("code_prompt", "") or "")

        # For a small set of known problematic examples, use a hand-specified canonical.
        if task_id in CANONICAL_OVERRIDES:
            canonical = CANONICAL_OVERRIDES[task_id]
        elif idx in CANONICAL_OVERRIDES:
            canonical = CANONICAL_OVERRIDES[idx]

        canonical_full = code_prompt + "\n" + canonical

        if not entry_point:
            skipped_n += 1
            detailed = {
                "all_passed": False,
                "error": "missing entry_point",
                "output": None,
                "test_results": [{"passed": False, "output": None}],
            }
            ro = _to_reward_output(
                passed=False,
                detailed_results=detailed,
                task_id=task_id,
                entry_point=entry_point,
                idx=idx,
            )
            failed_n += 1
            if printed_failures < args.max_fail_print:
                print("\n" + "-" * 100)
                print(f"FAIL (missing entry_point) | idx={idx} | task_id={task_id}")
                print(ro)
                printed_failures += 1
            continue

        # bigcodebench_check_correctness prints per-call; swallow it to keep output readable.
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            passed, detailed = bigcodebench_check_correctness(test_code, canonical_full, entry_point)

        ro = _to_reward_output(
            passed=passed,
            detailed_results=detailed,
            task_id=task_id,
            entry_point=entry_point,
            idx=idx,
        )
        if not passed:
            print(f"canonical_full: {canonical_full}")
            print(f"ro: {ro}")

        if passed:
            passed_n += 1
        else:
            failed_n += 1
            if printed_failures < args.max_fail_print:
                print("\n" + "-" * 100)
                print(f"FAIL | idx={idx} | task_id={task_id} | entry_point={entry_point}")
                print(ro)
                printed_failures += 1

    denom = max(total - skipped_n, 1)
    print("\n" + "=" * 100)
    print(f"BugBench canonical solution check (split={args.split}, limit={args.limit or 'ALL'}):")
    print(f"  total:   {total}")
    print(f"  passed:  {passed_n}")
    print(f"  failed:  {failed_n}")
    print(f"  skipped: {skipped_n}  (missing entry_point)")
    print(f"  missing ds_orig match: {missing_orig_n}")
    print(f"  pass_rate (excluding skipped): {passed_n}/{denom} = {passed_n/denom:.4f}")
    print("=" * 100)


if __name__ == "__main__":
    main()