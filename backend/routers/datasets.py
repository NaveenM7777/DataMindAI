import json

from fastapi import APIRouter, File, HTTPException, UploadFile

from backend import services
from backend.schemas import DatasetInfo, DatasetSummary
from backend.store import store

router = APIRouter(prefix="/datasets", tags=["Datasets"])


@router.post("/upload", response_model=DatasetInfo, status_code=201)
async def upload_dataset(file: UploadFile = File(...)):
    """Upload a CSV or Excel file. Returns a dataset_id used by the other endpoints."""

    filename = file.filename or ""

    extension = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""

    if extension not in services.ALLOWED_EXTENSIONS:

        raise HTTPException(
            400, "Unsupported file type. Upload a .csv, .xlsx or .xls file."
        )

    content = await file.read()

    if not content:

        raise HTTPException(400, "The uploaded file is empty.")

    if len(content) > services.MAX_UPLOAD_BYTES:

        raise HTTPException(413, "File too large (limit is 20 MB).")

    try:

        df = services.read_dataframe(content, extension)

    except Exception as error:

        raise HTTPException(400, f"Could not read the file: {error}")

    if df.empty or df.shape[1] == 0:

        raise HTTPException(400, "The file has no data.")

    dataset_id = store.add_dataset(filename, df)

    return services.describe_dataset(store.get_dataset(dataset_id))


@router.get("/{dataset_id}", response_model=DatasetInfo)
def get_dataset(dataset_id: str):
    """Rows, columns, data types and missing values of an uploaded dataset."""

    try:

        return services.describe_dataset(services.get_dataset_or_404(dataset_id))

    except services.ServiceError as error:

        raise HTTPException(error.status_code, error.message)


@router.get("/{dataset_id}/preview")
def preview_dataset(dataset_id: str, rows: int = 5):
    """First rows of the dataset (1 to 100)."""

    rows = max(1, min(rows, 100))

    try:

        dataset = services.get_dataset_or_404(dataset_id)

    except services.ServiceError as error:

        raise HTTPException(error.status_code, error.message)

    return {
        "dataset_id": dataset_id,
        "rows": json.loads(dataset.df.head(rows).to_json(orient="records", date_format="iso")),
    }


@router.get("/{dataset_id}/summary", response_model=DatasetSummary)
def dataset_summary(dataset_id: str):
    """Missing values, duplicates and statistics of the numeric columns."""

    try:

        return services.summarize_dataset(services.get_dataset_or_404(dataset_id))

    except services.ServiceError as error:

        raise HTTPException(error.status_code, error.message)
