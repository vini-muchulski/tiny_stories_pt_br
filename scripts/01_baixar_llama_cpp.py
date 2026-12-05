import hashlib
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen


RELEASE = "b12676"
PLATFORM = "ubuntu-cuda-12.8-x64"
RELEASE_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{RELEASE}"
BINARY_ARCHIVE = f"llama-{RELEASE}-bin-{PLATFORM}.tar.gz"
CUDA_ARCHIVE = f"cudart-{BINARY_ARCHIVE}"
BINARY_SHA256 = "f92c568b56fa39afb92ead65a899a618d2ef29cff4ca2b739d51eb777c55b12e"
CUDA_SHA256 = "7950380b5b88ce0f7ef082f3a86c23a93a11f39dad9c3a7a0d838ad017d1e4b3"
ROOT = Path(__file__).resolve().parent.parent
INSTALL_ROOT = ROOT / "bin" / "llama_cpp"
INSTALL_DIR = INSTALL_ROOT / f"{RELEASE}-cuda12.8"


def download_and_extract(filename, expected_sha256, work_dir):
    archive_path = work_dir / filename
    checksum = hashlib.sha256()

    print(f"Baixando {filename}", flush=True)
    with urlopen(f"{RELEASE_URL}/{filename}", timeout=60) as response, archive_path.open("wb") as output:
        while chunk := response.read(1024 * 1024):
            checksum.update(chunk)
            output.write(chunk)

    if checksum.hexdigest() != expected_sha256:
        raise RuntimeError(f"SHA-256 inválido para {filename}")

    print(f"Extraindo {filename}", flush=True)
    with tarfile.open(archive_path, "r:gz") as archive:
        archive.extractall(work_dir, filter="data")


def main():
    if INSTALL_DIR.exists():
        print(f"O diretório já existe em {INSTALL_DIR}")
        return

    INSTALL_ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=INSTALL_ROOT) as temp_dir:
        work_dir = Path(temp_dir)
        download_and_extract(BINARY_ARCHIVE, BINARY_SHA256, work_dir)
        download_and_extract(CUDA_ARCHIVE, CUDA_SHA256, work_dir)

        binary_dir = work_dir / f"llama-{RELEASE}"
        cuda_dir = work_dir / CUDA_ARCHIVE.removesuffix(".tar.gz")
        for library in cuda_dir.iterdir():
            library.rename(binary_dir / library.name)

        binary_dir.rename(INSTALL_DIR)

    print(f"llama-server instalado em {INSTALL_DIR / 'llama-server'}")


if __name__ == "__main__":
    main()
