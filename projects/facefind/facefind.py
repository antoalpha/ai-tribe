"""FaceFind AI: search for a reference face in a video using ChromaDB.

Place this file in the CS16-RAG-InDetail project root. Video and picture files
are read from Source, FaceFind collections are stored alongside the existing
Chroma database, and reports are written to Reports/FaceFind.
"""

from __future__ import annotations

import csv
import hashlib
import sys
import time
from datetime import datetime
from pathlib import Path
from shutil import copy2

import chromadb
import cv2
import numpy as np
from insightface.app import FaceAnalysis


PROJECT_ROOT = Path(__file__).resolve().parent
SOURCE_DIR = PROJECT_ROOT / "Source"
VECTOR_DB_DIR = PROJECT_ROOT / "knowledge_base" / "vector_database"
FRAME_DIR = PROJECT_ROOT / "knowledge_base" / "facefind_frames"
REPORT_DIR = PROJECT_ROOT / "Reports" / "FaceFind"

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
SAMPLE_SECONDS = 1.0
MATCH_THRESHOLD = 0.45
REFERENCE_EXISTENCE_THRESHOLD = 0.65
MAX_RESULTS = 20

# These names are intentionally separate from the existing RAG collection.
FACE_COLLECTION = "facefind_video_faces"
VIDEO_COLLECTION = "facefind_video_registry"
REFERENCE_COLLECTION = "facefind_reference_faces"


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def request_source_file(prompt: str, extensions: set[str]) -> Path:
    while True:
        name = input(prompt).strip().strip('"')
        if name.lower() in {"quit", "exit"}:
            raise KeyboardInterrupt
        candidate = (SOURCE_DIR / name).resolve()
        if SOURCE_DIR.resolve() not in candidate.parents:
            print("Enter only a filename located directly inside the Source folder.")
        elif candidate.suffix.lower() not in extensions:
            print(f"Unsupported extension. Allowed: {', '.join(sorted(extensions))}")
        elif not candidate.is_file():
            print(f"File not found: {candidate}")
        else:
            return candidate


def normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    length = np.linalg.norm(vector)
    if length == 0:
        raise ValueError("A zero-length face embedding was generated.")
    return vector / length


class FaceEngine:
    def __init__(self) -> None:
        print("Loading InsightFace model...")
        self.app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        self.app.prepare(ctx_id=-1, det_size=(640, 640))

    def detect(self, image: np.ndarray):
        return [] if image is None or image.size == 0 else self.app.get(image)

    def reference_embedding(self, image_path: Path) -> np.ndarray:
        faces = self.detect(cv2.imread(str(image_path)))
        if not faces:
            raise ValueError("No face was detected in the reference picture.")
        if len(faces) > 1:
            raise ValueError("The reference picture must contain exactly one visible face.")
        return normalize(faces[0].embedding)


class FaceStore:
    def __init__(self) -> None:
        VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(VECTOR_DB_DIR))
        self.faces = self.client.get_or_create_collection(
            FACE_COLLECTION, metadata={"hnsw:space": "cosine"}, embedding_function=None
        )
        self.videos = self.client.get_or_create_collection(VIDEO_COLLECTION, embedding_function=None)
        self.references = self.client.get_or_create_collection(
            REFERENCE_COLLECTION, metadata={"hnsw:space": "cosine"}, embedding_function=None
        )

    def video_metadata(self, video_hash: str) -> dict | None:
        result = self.videos.get(ids=[video_hash], include=["metadatas"])
        return result["metadatas"][0] if result.get("ids") else None

    def video_face_count(self, video_hash: str) -> int:
        result = self.faces.get(where={"video_hash": video_hash}, include=[])
        return len(result.get("ids", []))

    def save_video(self, video_hash: str, metadata: dict) -> None:
        self.videos.upsert(ids=[video_hash], embeddings=[[0.0]], metadatas=[metadata])

    def save_faces(self, ids: list[str], embeddings: list[list[float]], metadata: list[dict]) -> None:
        if ids:
            self.faces.upsert(ids=ids, embeddings=embeddings, metadatas=metadata)

    def query_video(self, embedding: list[float], video_hash: str, count: int) -> dict:
        available = self.video_face_count(video_hash)
        if available == 0:
            return {"distances": [[]], "metadatas": [[]]}
        return self.faces.query(
            query_embeddings=[embedding], n_results=min(count, available),
            where={"video_hash": video_hash}, include=["distances", "metadatas"]
        )

    def check_reference(self, image_hash: str, embedding: list[float]) -> dict:
        exact = self.references.get(ids=[image_hash], include=["metadatas"])
        if exact.get("ids"):
            return {"status": "EXACT IMAGE ALREADY EXISTS", "name": exact["metadatas"][0]["image_name"], "similarity": 1.0}
        if self.references.count() == 0:
            return {"status": "NEW REFERENCE IMAGE", "name": None, "similarity": None}
        result = self.references.query(query_embeddings=[embedding], n_results=1, include=["distances", "metadatas"])
        similarity = 1.0 - float(result["distances"][0][0])
        return {
            "status": "MATCHING FACE ALREADY EXISTS" if similarity >= REFERENCE_EXISTENCE_THRESHOLD else "NEW REFERENCE IMAGE",
            "name": result["metadatas"][0][0]["image_name"] if similarity >= REFERENCE_EXISTENCE_THRESHOLD else None,
            "similarity": similarity,
        }

    def save_reference(self, image_hash: str, name: str, embedding: list[float]) -> None:
        self.references.upsert(ids=[image_hash], embeddings=[embedding], metadatas=[{"image_name": name}])


def video_properties(video: Path) -> dict:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError("The video could not be opened.")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0:
            raise ValueError("The video's frame rate could not be determined.")
        return {
            "fps": fps, "frames": frames, "duration": frames / fps,
            "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
    finally:
        capture.release()


def index_video(video: Path, video_hash: str, engine: FaceEngine, store: FaceStore) -> tuple[int, int]:
    capture = cv2.VideoCapture(str(video))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not capture.isOpened() or fps <= 0:
        capture.release()
        raise ValueError("The video could not be read correctly.")
    step = max(1, round(fps * SAMPLE_SECONDS))
    destination = FRAME_DIR / video_hash[:20]
    destination.mkdir(parents=True, exist_ok=True)
    ids, embeddings, metadatas = [], [], []
    frame_number = sampled = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_number % step == 0:
                sampled += 1
                faces = engine.detect(frame)
                if faces:
                    frame_path = destination / f"frame_{frame_number:09d}.jpg"
                    cv2.imwrite(str(frame_path), frame)
                    for face_number, face in enumerate(faces):
                        x1, y1, x2, y2 = [int(value) for value in face.bbox]
                        ids.append(f"{video_hash}_{frame_number}_{face_number}")
                        embeddings.append(normalize(face.embedding).tolist())
                        metadatas.append({
                            "video_hash": video_hash, "video_name": video.name,
                            "frame_number": frame_number, "timestamp_seconds": frame_number / fps,
                            "face_number": face_number, "frame_path": str(frame_path),
                            "bbox_x1": x1, "bbox_y1": y1, "bbox_x2": x2, "bbox_y2": y2,
                        })
            frame_number += 1
    finally:
        capture.release()
    store.save_faces(ids, embeddings, metadatas)
    return sampled, len(ids)


def search_video(reference: np.ndarray, video_hash: str, store: FaceStore, output_dir: Path) -> list[dict]:
    result = store.query_video(reference.tolist(), video_hash, MAX_RESULTS * 4)
    matches, last_timestamp = [], -10.0
    output_dir.mkdir(parents=True, exist_ok=True)
    for distance, metadata in zip(result.get("distances", [[]])[0], result.get("metadatas", [[]])[0]):
        similarity = 1.0 - float(distance)
        timestamp = float(metadata["timestamp_seconds"])
        if similarity < MATCH_THRESHOLD or abs(timestamp - last_timestamp) < 0.75:
            continue
        frame = cv2.imread(metadata["frame_path"])
        if frame is None:
            continue
        x1, y1, x2, y2 = [int(metadata[key]) for key in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 220, 40), 3)
        cv2.putText(frame, f"Similarity: {similarity:.3f}", (x1, max(25, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 220, 40), 2)
        output = output_dir / f"match_{len(matches) + 1:03d}_frame_{int(metadata['frame_number']):09d}.jpg"
        cv2.imwrite(str(output), frame)
        matches.append({"similarity": similarity, "timestamp": timestamp, "frame": int(metadata["frame_number"]), "face": int(metadata["face_number"]), "output": str(output)})
        last_timestamp = timestamp
        if len(matches) >= MAX_RESULTS:
            break
    return matches


def clock(seconds: float) -> str:
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(int(minutes), 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:05.2f}"


def rating(score: float) -> str:
    return "HIGH" if score >= 0.70 else "MEDIUM" if score >= 0.55 else "LOW"


def write_report(report_id: str, video: Path, video_hash: str, props: dict, video_status: str,
                 prior_name: str | None, sampled: int, faces: int, picture: Path, picture_hash: str,
                 reference_status: dict, matches: list[dict], timings: dict, frames_dir: Path) -> tuple[Path, Path]:
    folder = REPORT_DIR / report_id
    txt_path, csv_path = folder / f"{report_id}.txt", folder / f"{report_id}_matches.csv"
    best = max((item["similarity"] for item in matches), default=0.0)
    found = bool(matches)
    lines = [
        "=" * 88, "FACEFIND AI - SEARCH REPORT".center(88), "=" * 88,
        f"Report ID                  : {report_id}",
        f"Report Generated           : {datetime.now().strftime('%B %d, %Y, %I:%M:%S %p')}",
        f"Overall Result             : {'PROBABLE MATCH FOUND' if found else 'NO PROBABLE MATCH FOUND'}", "",
        "1. VIDEO INFORMATION", "-" * 88,
        f"Submitted Filename         : {video.name}", f"Source Location            : {video}",
        f"Video Duration             : {clock(props['duration'])}",
        f"Video Resolution           : {props['width']} x {props['height']}",
        f"Frame Rate                 : {props['fps']:.2f} FPS", f"Total Frames               : {props['frames']:,}",
        f"Video Fingerprint          : {video_hash}", f"Database Status            : {video_status}",
        f"Previously Stored As       : {prior_name or 'Not applicable'}",
        f"Embeddings Reused          : {'Yes' if video_status == 'VIDEO ALREADY EXISTS' else 'No'}",
        f"Frames Sampled             : {sampled:,}", f"Face Embeddings Available  : {faces:,}", "",
        "2. REFERENCE-PICTURE INFORMATION", "-" * 88,
        f"Submitted Filename         : {picture.name}", f"Source Location            : {picture}",
        f"Reference Fingerprint      : {picture_hash}", f"Reference Status           : {reference_status['status']}",
        f"Previously Stored As       : {reference_status['name'] or 'Not applicable'}",
        f"Stored-Reference Similarity: {reference_status['similarity'] if reference_status['similarity'] is not None else 'Not applicable'}", "",
        "3. FACE-COMPARISON RESULT", "-" * 88,
        f"Person Found               : {'YES - PROBABLE MATCH' if found else 'NO'}",
        "Search Method              : Cosine similarity in ChromaDB",
        f"Selected Threshold         : {MATCH_THRESHOLD:.3f}", f"Best Similarity            : {best:.3f}",
        f"Unique Match Moments       : {len(matches)}", "", "4. MATCH DETAILS", "-" * 88,
        f"{'Match':<7}{'Timestamp':<15}{'Frame':<12}{'Similarity':<15}{'Rating':<12}Highlighted frame",
    ]
    for index, item in enumerate(matches, 1):
        lines.append(f"{index:<7}{clock(item['timestamp']):<15}{item['frame']:<12,}{item['similarity']:<15.3f}{rating(item['similarity']):<12}{Path(item['output']).name}")
    if not matches:
        lines.append("No indexed face exceeded the selected similarity threshold.")
    lines += ["", "5. PERFORMANCE INFORMATION", "-" * 88,
              f"Fingerprint Check          : {timings['fingerprint']:.3f} seconds",
              f"Video Indexing             : {timings['indexing']:.3f} seconds",
              f"Reference Processing       : {timings['reference']:.3f} seconds",
              f"ChromaDB Search            : {timings['search']:.3f} seconds",
              f"Total Execution Time       : {timings['total']:.3f} seconds", "",
              "6. FINAL CONCLUSION", "-" * 88,
              (f"Found {len(matches)} probable matching moment(s); best cosine similarity: {best:.3f}. Human review is recommended."
               if found else "No match exceeded the threshold. This does not prove absence; video quality and sampling can cause missed detections."),
              "", "Automated similarity result; not definitive proof of identity.", "=" * 88]
    txt_path.write_text("\n".join(lines), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fields = ["match", "timestamp_seconds", "timestamp", "frame_number", "face_number", "cosine_similarity", "rating", "highlighted_frame"]
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for index, item in enumerate(matches, 1):
            writer.writerow({"match": index, "timestamp_seconds": f"{item['timestamp']:.3f}", "timestamp": clock(item["timestamp"]), "frame_number": item["frame"], "face_number": item["face"], "cosine_similarity": f"{item['similarity']:.6f}", "rating": rating(item["similarity"]), "highlighted_frame": item["output"]})
    return txt_path, csv_path


def main() -> None:
    for directory in (SOURCE_DIR, FRAME_DIR, REPORT_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    print("=" * 76); print("FACEFIND AI - VIDEO PERSON SEARCH USING CHROMADB".center(76)); print("=" * 76)
    print(f"Source directory : {SOURCE_DIR}")
    print(f"Vector database  : {VECTOR_DB_DIR}")
    print("Existing RAG collections will not be modified. Type 'quit' to exit.\n")
    started = time.perf_counter()
    video = request_source_file("Enter video filename: ", VIDEO_EXTENSIONS)
    tick = time.perf_counter(); video_hash = file_hash(video); fingerprint_time = time.perf_counter() - tick
    props, store, engine = video_properties(video), FaceStore(), FaceEngine()
    prior, indexing_time = store.video_metadata(video_hash), 0.0
    if prior and store.video_face_count(video_hash):
        video_status = "VIDEO ALREADY EXISTS"
        sampled, faces = int(prior["frames_sampled"]), store.video_face_count(video_hash)
        print(f"\nVideo already exists in the database as: {prior['original_name']}")
        print(f"Reusing {faces} stored face embeddings.")
    else:
        video_status = "NEW VIDEO - PIPELINE EXECUTED"
        print("\nVideo embeddings not found. Running the indexing pipeline...")
        tick = time.perf_counter(); sampled, faces = index_video(video, video_hash, engine, store); indexing_time = time.perf_counter() - tick
        if faces == 0:
            raise ValueError("No faces were detected in the sampled video frames.")
        store.save_video(video_hash, {"original_name": video.name, "frames_sampled": sampled, "faces_indexed": faces, "sample_seconds": SAMPLE_SECONDS})
        print(f"Stored {faces} embeddings from {sampled} sampled frames.")

    picture = request_source_file("\nEnter reference picture filename: ", IMAGE_EXTENSIONS)
    tick = time.perf_counter(); picture_hash = file_hash(picture); reference = engine.reference_embedding(picture)
    reference_status = store.check_reference(picture_hash, reference.tolist()); reference_time = time.perf_counter() - tick
    print(f"Reference status: {reference_status['status']}")
    if reference_status["name"]:
        print(f"Previously stored as: {reference_status['name']}")
    store.save_reference(picture_hash, picture.name, reference.tolist())
    report_id = "FF-" + datetime.now().strftime("%Y%m%d-%H%M%S")
    frames_dir = REPORT_DIR / report_id / "highlighted_frames"
    tick = time.perf_counter(); matches = search_video(reference, video_hash, store, frames_dir); search_time = time.perf_counter() - tick
    timings = {"fingerprint": fingerprint_time, "indexing": indexing_time, "reference": reference_time, "search": search_time, "total": time.perf_counter() - started}
    txt_path, csv_path = write_report(report_id, video, video_hash, props, video_status, prior.get("original_name") if prior else None, sampled, faces, picture, picture_hash, reference_status, matches, timings, frames_dir)
    print("\n" + "=" * 76); print("PROBABLE MATCH FOUND" if matches else "NO PROBABLE MATCH FOUND")
    print(f"Matches            : {len(matches)}")
    print(f"Best similarity    : {max((m['similarity'] for m in matches), default=0.0):.3f}")
    print(f"Text report        : {txt_path}"); print(f"CSV report         : {csv_path}")
    print(f"Highlighted frames : {frames_dir}"); print("=" * 76)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nFaceFind stopped by user.")
    except Exception as error:
        print(f"\nERROR: {error}")
        sys.exit(1)
