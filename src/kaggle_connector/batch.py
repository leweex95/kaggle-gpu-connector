"""Model-independent, single-job batch transport."""
import hashlib
import io
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from .errors import KaggleJobError

_OUTPUT = "kaggle_batch_results.zip"
_MAX_SOURCE = 900_000
_MAX_ITEMS = 128
_MAX_OUTPUT = 512 * 1024 * 1024


def build_batch_source(worker, items):
    """Build source from trusted Python defining initialize() and process_item(state, item).

    Items are JSON data, not executable source. Each result must be bytes.
    """
    if not isinstance(items, list) or not 1 <= len(items) <= _MAX_ITEMS:
        raise ValueError("Batch must contain 1–128 items")
    if isinstance(worker, Path):
        worker = worker.read_text(encoding="utf-8")
    if not isinstance(worker, str) or not worker.strip():
        raise ValueError("Worker must be Python source or a Path")
    compile(worker, "<batch-worker>", "exec")
    payload = json.dumps(items, ensure_ascii=True, allow_nan=False)
    # Execute worker separately to support future imports and keep its globals isolated.
    source = (
        "import json, hashlib, zipfile, time\n"
        "namespace = {'__name__': '__main__'}\n"
        f"exec(compile({worker!r}, '<batch-worker>', 'exec'), namespace)\n"
        f"items = json.loads({payload!r})\n"
        "start = time.monotonic()\n"
        "state = namespace['initialize']()\n"
        "setup_seconds = time.monotonic() - start\n"
        "records = []\n"
        "total_bytes = 0\n"
        f"with zipfile.ZipFile({_OUTPUT!r}, 'w', compression=zipfile.ZIP_STORED) as archive:\n"
        "    for index, item in enumerate(items):\n"
        "        start = time.monotonic()\n"
        "        result = namespace['process_item'](state, item)\n"
        "        elapsed = time.monotonic() - start\n"
        "        if not isinstance(result, bytes):\n"
        "            raise TypeError('Batch result must be bytes')\n"
        "        total_bytes += len(result)\n"
        f"        if total_bytes > {_MAX_OUTPUT}:\n"
        "            raise ValueError('Batch output exceeds size limit')\n"
        "        name = f'result-{index:04d}.bin'\n"
        "        archive.writestr(name, result)\n"
        "        records.append({'index': index, 'size': len(result), 'sha256': hashlib.sha256(result).hexdigest(), 'seconds': elapsed})\n"
        "    archive.writestr('manifest.json', json.dumps({'version': 1, 'setup_seconds': setup_seconds, 'results': records}, allow_nan=False))\n"
    )
    if len(source.encode("utf-8")) > _MAX_SOURCE:
        raise ValueError("Batch source exceeds 900 KB; reduce batch size or use staged inputs")
    return source


def decode_batch_results(data, count):
    """Validate a complete manifest and return results in original input order."""
    try:
        with ZipFile(io.BytesIO(data)) as archive:
            names = [f"result-{index:04d}.bin" for index in range(count)]
            if sorted(archive.namelist()) != sorted(["manifest.json", *names]):
                raise ValueError("Unexpected or missing batch output files")
            if sum(info.file_size for info in archive.infolist()) > _MAX_OUTPUT + 65536:
                raise ValueError("Batch output exceeds size limit")
            manifest = json.loads(archive.read("manifest.json"))
            records = manifest["results"]
            if manifest["version"] != 1 or len(records) != count:
                raise ValueError("Invalid batch manifest")
            output = []
            for index, name in enumerate(names):
                record = records[index]
                result = archive.read(name)
                if (record["index"] != index or record["size"] != len(result)
                        or record["sha256"] != hashlib.sha256(result).hexdigest()):
                    raise ValueError("Batch result failed integrity validation")
                output.append(result)
            return output, manifest
    except (BadZipFile, KeyError, TypeError, ValueError, RuntimeError, EOFError, OSError) as exc:
        raise KaggleJobError("Invalid or incomplete batch output") from exc


def run_batch(manager, worker, items, **job_options):
    """Submit one job; no implicit item-level retries or partial successes."""
    source = build_batch_source(worker, items)
    data = manager.run_python(source, output_file=_OUTPUT, **job_options)
    return decode_batch_results(data, len(items))
