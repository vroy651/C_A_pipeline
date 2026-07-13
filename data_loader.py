import os
import zipfile
import requests
import fitz  # PyMuPDF
import glob
import re
from tqdm import tqdm

CUAD_ZIP_URL = "https://zenodo.org/records/4595826/files/CUAD_v1.zip"
DATA_DIR = "data"
ZIP_PATH = os.path.join(DATA_DIR, "CUAD_v1.zip")
EXTRACT_DIR = os.path.join(DATA_DIR, "CUAD_v1")


def download_dataset():
    """Downloads the CUAD dataset if not already present."""
    os.makedirs(DATA_DIR, exist_ok=True)

    if os.path.exists(ZIP_PATH) and os.path.getsize(ZIP_PATH) > 0:
        print("Dataset already downloaded.")
        return

    try:
        response = requests.get(CUAD_ZIP_URL, stream=True, allow_redirects=True, timeout=60)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        # Clean up any partial file and fail loudly with a clear message
        if os.path.exists(ZIP_PATH):
            os.remove(ZIP_PATH)
        raise RuntimeError(
            f"Failed to download CUAD dataset from {CUAD_ZIP_URL}: {e}\n"
            "If this URL has moved, download the zip manually from "
            "https://zenodo.org/records/4595826 and place it at "
            f"'{ZIP_PATH}'."
        ) from e

    total_size = int(response.headers.get('content-length', 0))
    block_size = 1024 * 1024  # 1 MB

    tmp_path = ZIP_PATH + ".part"
    try:
        with open(tmp_path, 'wb') as file, tqdm(
            desc=ZIP_PATH,
            total=total_size,
            unit='iB',
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for data in response.iter_content(block_size):
                bar.update(len(data))
                file.write(data)
        os.replace(tmp_path, ZIP_PATH)
        print("Download complete.")
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def extract_dataset():
    """Extracts the dataset if not already extracted."""
    already_has_pdfs = os.path.exists(EXTRACT_DIR) and (
        glob.glob(os.path.join(EXTRACT_DIR, "**", "*.pdf"), recursive=True)
        or glob.glob(os.path.join(EXTRACT_DIR, "**", "*.PDF"), recursive=True)
    )
    if already_has_pdfs:
        print("Dataset already extracted.")
        return

    print("Extracting dataset...")
    with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
        all_names = zip_ref.namelist()

        # The top-level folder name inside the zip can vary between releases
        # (e.g. "CUAD_v1/..." vs "CUAD_v1.json"/"full_contract_pdf/..."), so
        # detect the actual prefix that contains the PDFs instead of
        # hardcoding it.
        pdf_members = [f for f in all_names if f.lower().endswith(".pdf")]
        if not pdf_members:
            raise RuntimeError(
                f"No PDF files found inside {ZIP_PATH}. The archive layout may "
                "have changed - inspect it manually."
            )

        # extractall() creates any needed parent directories automatically,
        # so we only need to pass the actual PDF file members - no need to
        # (and some zips don't even have) separate directory entries.
        zip_ref.extractall(DATA_DIR, members=pdf_members)
    print("Extraction complete.")


def normalize_text(text: str) -> str:
    """Normalizes the extracted text."""
    # Remove excess whitespace and newlines
    text = re.sub(r'\s+', ' ', text)
    # Remove non-ascii characters or keep basic ones
    text = text.encode('ascii', 'ignore').decode('ascii')
    return text.strip()


def load_pdf_subset(num_contracts=50):
    """Loads a subset of contracts from the extracted PDFs and extracts text."""
    # Glob is case-sensitive on Linux, and CUAD ships a mix of .pdf/.PDF
    # extensions, so match both instead of silently dropping half the files.
    pdf_files = sorted(set(
        glob.glob(os.path.join(EXTRACT_DIR, "**", "*.pdf"), recursive=True)
        + glob.glob(os.path.join(EXTRACT_DIR, "**", "*.PDF"), recursive=True)
    ))

    if not pdf_files:
        raise RuntimeError(
            f"No PDF files found under {EXTRACT_DIR}. Run extract_dataset() "
            "first, or check that the CUAD zip actually contains PDFs."
        )

    # Sort to ensure reproducibility
    pdf_files.sort()

    subset_files = pdf_files[:num_contracts]
    contracts_data = []

    print(f"Extracting text from {len(subset_files)} PDF contracts...")
    for pdf_path in tqdm(subset_files):
        contract_id = os.path.basename(pdf_path).replace(".pdf", "").replace(".PDF", "")

        text = ""
        try:
            with fitz.open(pdf_path) as doc:
                for page in doc:
                    text += page.get_text("text") + " "
        except Exception as e:
            print(f"Error reading {pdf_path}: {e}")
            continue

        normalized_text = normalize_text(text)
        if not normalized_text:
            print(f"Warning: no extractable text in {pdf_path}, skipping.")
            continue

        contracts_data.append({
            "contract_id": contract_id,
            "text": normalized_text
        })

    return contracts_data


def prepare_data(num_contracts=50):
    """Orchestrates data loading: download, extract, and read."""
    download_dataset()
    extract_dataset()
    return load_pdf_subset(num_contracts)


if __name__ == "__main__":
    # Test data loader
    data = prepare_data(2)
    for doc in data:
        print(f"Contract: {doc['contract_id']}")
        print(f"Text snippet: {doc['text'][:500]}...")