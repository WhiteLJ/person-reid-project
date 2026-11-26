"""SQLite persistence for GalleryPerson records.

This module is deliberately independent from the in-memory TargetGallery
business rules.  It stores only GalleryPerson data and a monotonic allocator
for person IDs; runtime SessionTarget and Track state is never persisted.
"""

from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Sequence
from pathlib import Path
from typing import Iterator
import sqlite3

import numpy as np

from .gallery import GalleryPerson
EMBEDDING_DIMENSION = 512
EMBEDDING_DTYPE = "float32"
_EMBEDDING_BYTES = EMBEDDING_DIMENSION * np.dtype("<f4").itemsize
_NEXT_PERSON_ID_KEY = "next_person_id"


class RepositoryError(RuntimeError):
    """Raised when Gallery persistence or validation fails."""


class GalleryRepository:
    """Persist GalleryPerson records in a small, self-contained SQLite DB."""

    def __init__(self, database_path: str | Path) -> None:
        self.path = Path(database_path)

    def initialize(self) -> None:
        """Create the database directory, schema, and ID allocator."""

        with self._transaction() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS gallery_person (
                    person_id INTEGER PRIMARY KEY,
                    label TEXT NOT NULL,
                    centroid BLOB NOT NULL,
                    centroid_dim INTEGER NOT NULL,
                    centroid_dtype TEXT NOT NULL,
                    body_present INTEGER NOT NULL DEFAULT 1,
                    recognition_enabled INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NULL,
                    CHECK (centroid_dim = 512),
                    CHECK (centroid_dtype = 'float32')
                );

                CREATE TABLE IF NOT EXISTS gallery_embedding (
                    person_id INTEGER NOT NULL,
                    embedding_index INTEGER NOT NULL,
                    embedding BLOB NOT NULL,
                    embedding_dim INTEGER NOT NULL,
                    embedding_dtype TEXT NOT NULL,
                    PRIMARY KEY (person_id, embedding_index),
                    FOREIGN KEY (person_id)
                        REFERENCES gallery_person(person_id)
                        ON DELETE CASCADE,
                    CHECK (embedding_index >= 0),
                    CHECK (embedding_dim = 512),
                    CHECK (embedding_dtype = 'float32')
                );

                CREATE TABLE IF NOT EXISTS gallery_face_embedding (
                    person_id INTEGER NOT NULL,
                    embedding_index INTEGER NOT NULL,
                    embedding BLOB NOT NULL,
                    embedding_dim INTEGER NOT NULL,
                    embedding_dtype TEXT NOT NULL,
                    PRIMARY KEY (person_id, embedding_index),
                    FOREIGN KEY (person_id)
                        REFERENCES gallery_person(person_id)
                        ON DELETE CASCADE,
                    CHECK (embedding_index >= 0),
                    CHECK (embedding_dim = 512),
                    CHECK (embedding_dtype = 'float32')
                );

                CREATE TABLE IF NOT EXISTS gallery_meta (
                    key TEXT PRIMARY KEY,
                    value INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS gallery_person_snapshot (
                    person_id INTEGER PRIMARY KEY,
                    image_jpeg BLOB NOT NULL,
                    FOREIGN KEY (person_id)
                        REFERENCES gallery_person(person_id)
                        ON DELETE CASCADE
                );
                """
            )
            columns = {
                str(row[1])
                for row in connection.execute(
                    "PRAGMA table_info(gallery_person)"
                ).fetchall()
            }
            if "recognition_enabled" not in columns:
                connection.execute(
                    "ALTER TABLE gallery_person ADD COLUMN "
                    "recognition_enabled INTEGER NOT NULL DEFAULT 0"
                )
            if "body_present" not in columns:
                connection.execute(
                    "ALTER TABLE gallery_person ADD COLUMN "
                    "body_present INTEGER NOT NULL DEFAULT 1"
                )
            if "created_at" not in columns:
                connection.execute(
                    "ALTER TABLE gallery_person ADD COLUMN created_at TEXT NULL"
                )
            connection.execute(
                """
                INSERT OR IGNORE INTO gallery_meta(key, value)
                VALUES (?, 1)
                """,
                (_NEXT_PERSON_ID_KEY,),
            )
            self._ensure_next_person_id(connection)

    def load_all(self) -> tuple[GalleryPerson, ...]:
        """Load all persisted people, validating every stored embedding."""

        self.initialize()
        connection = self._connect()
        try:
            person_rows = connection.execute(
                """
                SELECT person_id, label, centroid, centroid_dim, centroid_dtype,
                       body_present, recognition_enabled, created_at
                FROM gallery_person
                ORDER BY person_id
                """
            ).fetchall()
            embedding_rows = connection.execute(
                """
                SELECT person_id, embedding_index, embedding,
                       embedding_dim, embedding_dtype
                FROM gallery_embedding
                ORDER BY person_id, embedding_index
                """
            ).fetchall()
            face_rows = connection.execute(
                """
                SELECT person_id, embedding_index, embedding,
                       embedding_dim, embedding_dtype
                FROM gallery_face_embedding
                ORDER BY person_id, embedding_index
                """
            ).fetchall()
        except sqlite3.Error as exc:
            raise RepositoryError(
                f"failed to load Gallery from SQLite database: {self.path}"
            ) from exc
        finally:
            connection.close()

        references_by_person: dict[int, list[np.ndarray]] = {
            int(row[0]): [] for row in person_rows
        }
        face_references_by_person: dict[int, list[np.ndarray]] = {
            int(row[0]): [] for row in person_rows
        }
        for row in embedding_rows:
            person_id = int(row[0])
            if person_id not in references_by_person:
                raise RepositoryError(
                    f"database contains an embedding for unknown person_id={person_id}"
                )
            embedding_index = int(row[1])
            if embedding_index != len(references_by_person[person_id]):
                raise RepositoryError(
                    f"person_id={person_id} has non-contiguous embedding indexes"
                )
            references_by_person[person_id].append(
                self._decode_embedding(
                    row[2],
                    row[3],
                    row[4],
                    context=(
                        f"person_id={person_id} embedding_index={embedding_index}"
                    ),
                )
            )

        for row in face_rows:
            person_id = int(row[0])
            if person_id not in face_references_by_person:
                raise RepositoryError(
                    f"database contains a face embedding for unknown person_id={person_id}"
                )
            embedding_index = int(row[1])
            if embedding_index != len(face_references_by_person[person_id]):
                raise RepositoryError(
                    f"person_id={person_id} has non-contiguous face embedding indexes"
                )
            face_references_by_person[person_id].append(
                self._decode_embedding(
                    row[2], row[3], row[4],
                    context=(
                        f"person_id={person_id} face_embedding_index={embedding_index}"
                    ),
                )
            )

        people: list[GalleryPerson] = []
        for row in person_rows:
            person_id = int(row[0])
            label = row[1]
            if not isinstance(label, str) or not label.strip():
                raise RepositoryError(f"person_id={person_id} has an invalid label")
            body_present = bool(row[5])
            references = references_by_person[person_id] if body_present else []
            face_references = face_references_by_person[person_id]
            if body_present and not references:
                raise RepositoryError(f"person_id={person_id} has no reference embeddings")
            if not body_present and not face_references:
                raise RepositoryError(f"person_id={person_id} has no identity embeddings")
            centroid = (
                self._decode_embedding(
                    row[2], row[3], row[4],
                    context=f"person_id={person_id} centroid",
                )
                if body_present
                else np.empty((0,), dtype=np.float32)
            )
            face_centroid = (
                self._normalized_centroid(face_references)
                if face_references
                else np.empty((0,), dtype=np.float32)
            )
            people.append(
                GalleryPerson(
                    person_id=person_id,
                    label=label,
                    reference_embeddings=[reference.copy() for reference in references],
                    centroid=centroid.copy(),
                    face_reference_embeddings=[reference.copy() for reference in face_references],
                    face_centroid=face_centroid,
                    recognition_enabled=bool(row[6]),
                    created_at=row[7],
                )
            )
        return tuple(people)

    def load_next_person_id(self) -> int:
        """Return a validated, monotonic next ID and repair stale low metadata."""

        self.initialize()
        with self._transaction() as connection:
            return self._ensure_next_person_id(connection)

    def save_person(self, person: GalleryPerson) -> None:
        """Atomically insert one person, all references, and allocator metadata."""

        person_id = self._validate_person_id(person.person_id)
        label = self._validate_label(person.label, person_id)
        body_present = person.has_body_features
        centroid_blob = (
            self._encode_embedding(
                person.centroid,
                context=f"person_id={person_id} centroid",
            )
            if body_present
            else self._encode_zero_placeholder()
        )
        reference_blobs = [
            self._encode_embedding(
                reference,
                context=f"person_id={person_id} embedding_index={index}",
            )
            for index, reference in enumerate(person.reference_embeddings)
        ]
        if not reference_blobs:
            if not person.face_reference_embeddings:
                raise RepositoryError(f"person_id={person_id} must contain Body or Face embeddings")
        face_reference_blobs = [
            self._encode_embedding(
                reference,
                context=f"person_id={person_id} face_embedding_index={index}",
            )
            for index, reference in enumerate(person.face_reference_embeddings)
        ]

        self.initialize()
        try:
            with self._transaction() as connection:
                next_person_id = self._ensure_next_person_id(connection)
                if person_id < next_person_id:
                    raise RepositoryError(
                        f"person_id={person_id} would reuse an allocated historical ID"
                    )
                connection.execute(
                    """
                    INSERT INTO gallery_person(
                        person_id, label, centroid, centroid_dim, centroid_dtype,
                        body_present, recognition_enabled, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        person_id,
                        label,
                        centroid_blob,
                        EMBEDDING_DIMENSION,
                        EMBEDDING_DTYPE,
                        1 if body_present else 0,
                        1 if person.recognition_enabled else 0,
                        person.created_at,
                    ),
                )
                connection.executemany(
                    """
                    INSERT INTO gallery_embedding(
                        person_id, embedding_index, embedding,
                        embedding_dim, embedding_dtype
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            person_id,
                            index,
                            blob,
                            EMBEDDING_DIMENSION,
                            EMBEDDING_DTYPE,
                        )
                        for index, blob in enumerate(reference_blobs)
                    ],
                )
                connection.executemany(
                    """
                    INSERT INTO gallery_face_embedding(
                        person_id, embedding_index, embedding,
                        embedding_dim, embedding_dtype
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            person_id,
                            index,
                            blob,
                            EMBEDDING_DIMENSION,
                            EMBEDDING_DTYPE,
                        )
                        for index, blob in enumerate(face_reference_blobs)
                    ],
                )
                connection.execute(
                    """
                    UPDATE gallery_meta
                    SET value = MAX(value, ?)
                    WHERE key = ?
                    """,
                    (person_id + 1, _NEXT_PERSON_ID_KEY),
                )
        except sqlite3.IntegrityError as exc:
            raise RepositoryError(
                f"failed to save person_id={person_id}: database constraint error"
            ) from exc
        except sqlite3.Error as exc:
            raise RepositoryError(
                f"failed to save person_id={person_id} in {self.path}"
            ) from exc

    def update_person_features(
        self,
        person_id: int,
        reference_embeddings: Sequence[np.ndarray],
        centroid: np.ndarray,
    ) -> None:
        """Atomically replace one person's centroid and reference embeddings.

        The person row and its child rows are updated in one transaction.  The
        stable person ID, label, and monotonic ID allocator are intentionally
        untouched.
        """

        person_id = self._validate_person_id(person_id)
        centroid_blob = self._encode_embedding(
            centroid,
            context=f"person_id={person_id} centroid",
        )
        reference_blobs = [
            self._encode_embedding(
                reference,
                context=f"person_id={person_id} embedding_index={index}",
            )
            for index, reference in enumerate(reference_embeddings)
        ]
        if not reference_blobs:
            raise RepositoryError(
                f"person_id={person_id} must contain at least one embedding"
            )

        self.initialize()
        try:
            with self._transaction() as connection:
                exists = connection.execute(
                    "SELECT 1 FROM gallery_person WHERE person_id = ?",
                    (person_id,),
                ).fetchone()
                if exists is None:
                    raise RepositoryError(
                        f"cannot update unknown person_id={person_id}"
                    )

                connection.execute(
                    """
                    UPDATE gallery_person
                    SET centroid = ?, centroid_dim = ?, centroid_dtype = ?, body_present = 1
                    WHERE person_id = ?
                    """,
                    (
                        centroid_blob,
                        EMBEDDING_DIMENSION,
                        EMBEDDING_DTYPE,
                        person_id,
                    ),
                )
                connection.execute(
                    "DELETE FROM gallery_embedding WHERE person_id = ?",
                    (person_id,),
                )
                connection.executemany(
                    """
                    INSERT INTO gallery_embedding(
                        person_id, embedding_index, embedding,
                        embedding_dim, embedding_dtype
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            person_id,
                            index,
                            blob,
                            EMBEDDING_DIMENSION,
                            EMBEDDING_DTYPE,
                        )
                        for index, blob in enumerate(reference_blobs)
                    ],
                )
        except RepositoryError:
            raise
        except sqlite3.IntegrityError as exc:
            raise RepositoryError(
                f"failed to update person_id={person_id}: database constraint error"
            ) from exc
        except sqlite3.Error as exc:
            raise RepositoryError(
                f"failed to update person_id={person_id} in {self.path}"
            ) from exc

    def update_person_face_features(
        self,
        person_id: int,
        face_reference_embeddings: Sequence[np.ndarray],
    ) -> None:
        """Atomically replace only the bounded Face reference bank."""

        person_id = self._validate_person_id(person_id)
        face_blobs = [
            self._encode_embedding(
                embedding,
                context=f"person_id={person_id} face_embedding_index={index}",
            )
            for index, embedding in enumerate(face_reference_embeddings)
        ]
        if not face_blobs:
            raise RepositoryError("Face reference bank must not be empty")
        self.initialize()
        try:
            with self._transaction() as connection:
                exists = connection.execute(
                    "SELECT 1 FROM gallery_person WHERE person_id = ?",
                    (person_id,),
                ).fetchone()
                if exists is None:
                    raise RepositoryError(f"cannot update unknown person_id={person_id}")
                connection.execute(
                    "DELETE FROM gallery_face_embedding WHERE person_id = ?",
                    (person_id,),
                )
                connection.executemany(
                    """
                    INSERT INTO gallery_face_embedding(
                        person_id, embedding_index, embedding,
                        embedding_dim, embedding_dtype
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    [
                        (person_id, index, blob, EMBEDDING_DIMENSION, EMBEDDING_DTYPE)
                        for index, blob in enumerate(face_blobs)
                    ],
                )
        except RepositoryError:
            raise
        except sqlite3.Error as exc:
            raise RepositoryError(
                f"failed to update Face features for person_id={person_id}"
            ) from exc

    def bootstrap_person_body_features(
        self, person_id: int, body_embedding: np.ndarray
    ) -> None:
        """Add the first Body feature to a Face-only identity without overwrite."""

        person_id = self._validate_person_id(person_id)
        body_blob = self._encode_embedding(
            body_embedding,
            context=f"person_id={person_id} bootstrap centroid",
        )
        self.initialize()
        try:
            with self._transaction() as connection:
                row = connection.execute(
                    "SELECT body_present FROM gallery_person WHERE person_id = ?",
                    (person_id,),
                ).fetchone()
                if row is None:
                    raise RepositoryError(f"cannot update unknown person_id={person_id}")
                if bool(row[0]):
                    return
                connection.execute(
                    "UPDATE gallery_person SET centroid = ?, centroid_dim = ?, centroid_dtype = ?, body_present = 1 WHERE person_id = ?",
                    (body_blob, EMBEDDING_DIMENSION, EMBEDDING_DTYPE, person_id),
                )
                connection.execute(
                    "DELETE FROM gallery_embedding WHERE person_id = ?",
                    (person_id,),
                )
                connection.execute(
                    "INSERT INTO gallery_embedding(person_id, embedding_index, embedding, embedding_dim, embedding_dtype) VALUES (?, 0, ?, ?, ?)",
                    (person_id, body_blob, EMBEDDING_DIMENSION, EMBEDDING_DTYPE),
                )
        except RepositoryError:
            raise
        except sqlite3.Error as exc:
            raise RepositoryError(
                f"failed to bootstrap Body features for person_id={person_id}"
            ) from exc

    def update_recognition_enabled(self, person_id: int, enabled: bool) -> None:
        """Persist only whether this identity participates in future recognition."""

        person_id = self._validate_person_id(person_id)
        self.initialize()
        try:
            with self._transaction() as connection:
                cursor = connection.execute(
                    "UPDATE gallery_person SET recognition_enabled = ? "
                    "WHERE person_id = ?",
                    (1 if enabled else 0, person_id),
                )
                if cursor.rowcount != 1:
                    raise RepositoryError(
                        f"cannot update recognition flag for unknown person_id={person_id}"
                    )
        except RepositoryError:
            raise
        except sqlite3.Error as exc:
            raise RepositoryError(
                f"failed to update recognition flag for person_id={person_id}"
            ) from exc

    def load_person(self, person_id: int) -> GalleryPerson | None:
        """Load one persisted person for consistency recovery after an apply error."""

        person_id = self._validate_person_id(person_id)
        return next(
            (person for person in self.load_all() if person.person_id == person_id),
            None,
        )

    def delete_person(self, person_id: int) -> bool:
        """Delete one person; SQLite cascades to all of its embeddings."""

        person_id = self._validate_person_id(person_id)
        self.initialize()
        try:
            with self._transaction() as connection:
                cursor = connection.execute(
                    "DELETE FROM gallery_person WHERE person_id = ?",
                    (person_id,),
                )
                return cursor.rowcount == 1
        except sqlite3.Error as exc:
            raise RepositoryError(
                f"failed to delete person_id={person_id} from {self.path}"
            ) from exc

    def delete_people(self, person_ids: Sequence[int]) -> tuple[int, ...]:
        """Delete several people and snapshots in one SQLite transaction."""

        ids = tuple(dict.fromkeys(self._validate_person_id(person_id) for person_id in person_ids))
        if not ids:
            return ()
        self.initialize()
        try:
            with self._transaction() as connection:
                deleted: list[int] = []
                for person_id in ids:
                    cursor = connection.execute(
                        "DELETE FROM gallery_person WHERE person_id = ?", (person_id,)
                    )
                    if cursor.rowcount:
                        deleted.append(person_id)
                return tuple(deleted)
        except sqlite3.Error as exc:
            raise RepositoryError(f"failed to batch-delete people from {self.path}") from exc

    def save_person_with_snapshot(self, person: GalleryPerson, image_jpeg: bytes) -> None:
        """Persist a new identity and its optional UI snapshot atomically."""

        person_id = self._validate_person_id(person.person_id)
        label = self._validate_label(person.label, person_id)
        body_present = person.has_body_features
        centroid_blob = (
            self._encode_embedding(person.centroid, context=f"person_id={person_id} centroid")
            if body_present
            else self._encode_zero_placeholder()
        )
        reference_blobs = [
            self._encode_embedding(reference, context=f"person_id={person_id} embedding_index={index}")
            for index, reference in enumerate(person.reference_embeddings)
        ]
        if not reference_blobs and not person.face_reference_embeddings:
            raise RepositoryError(f"person_id={person_id} must contain Body or Face embeddings")
        face_reference_blobs = [
            self._encode_embedding(
                reference,
                context=f"person_id={person_id} face_embedding_index={index}",
            )
            for index, reference in enumerate(person.face_reference_embeddings)
        ]
        if not isinstance(image_jpeg, (bytes, bytearray, memoryview)) or not image_jpeg:
            raise RepositoryError("person snapshot must be non-empty JPEG bytes")
        self.initialize()
        try:
            with self._transaction() as connection:
                next_person_id = self._ensure_next_person_id(connection)
                if person_id < next_person_id:
                    raise RepositoryError(f"person_id={person_id} would reuse an allocated historical ID")
                connection.execute(
                    "INSERT INTO gallery_person(person_id, label, centroid, centroid_dim, centroid_dtype, body_present, recognition_enabled, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (person_id, label, centroid_blob, EMBEDDING_DIMENSION, EMBEDDING_DTYPE, 1 if body_present else 0, 1 if person.recognition_enabled else 0, person.created_at),
                )
                connection.executemany(
                    "INSERT INTO gallery_embedding(person_id, embedding_index, embedding, embedding_dim, embedding_dtype) VALUES (?, ?, ?, ?, ?)",
                    [(person_id, index, blob, EMBEDDING_DIMENSION, EMBEDDING_DTYPE) for index, blob in enumerate(reference_blobs)],
                )
                connection.executemany(
                    "INSERT INTO gallery_face_embedding(person_id, embedding_index, embedding, embedding_dim, embedding_dtype) VALUES (?, ?, ?, ?, ?)",
                    [(person_id, index, blob, EMBEDDING_DIMENSION, EMBEDDING_DTYPE) for index, blob in enumerate(face_reference_blobs)],
                )
                connection.execute(
                    "INSERT INTO gallery_person_snapshot(person_id, image_jpeg) VALUES (?, ?)",
                    (person_id, bytes(image_jpeg)),
                )
                connection.execute(
                    "UPDATE gallery_meta SET value = MAX(value, ?) WHERE key = ?",
                    (person_id + 1, _NEXT_PERSON_ID_KEY),
                )
        except RepositoryError:
            raise
        except sqlite3.IntegrityError as exc:
            raise RepositoryError(f"failed to save person_id={person_id}: database constraint error") from exc
        except sqlite3.Error as exc:
            raise RepositoryError(f"failed to save person_id={person_id} in {self.path}") from exc

    def save_snapshot(self, person_id: int, image_jpeg: bytes) -> None:
        person_id = self._validate_person_id(person_id)
        if not isinstance(image_jpeg, (bytes, bytearray, memoryview)) or not image_jpeg:
            raise RepositoryError("person snapshot must be non-empty JPEG bytes")
        self.initialize()
        try:
            with self._transaction() as connection:
                exists = connection.execute(
                    "SELECT 1 FROM gallery_person WHERE person_id = ?", (person_id,)
                ).fetchone()
                if exists is None:
                    raise RepositoryError(f"cannot save snapshot for unknown person_id={person_id}")
                connection.execute(
                    "INSERT OR REPLACE INTO gallery_person_snapshot(person_id, image_jpeg) VALUES (?, ?)",
                    (person_id, bytes(image_jpeg)),
                )
        except RepositoryError:
            raise
        except sqlite3.Error as exc:
            raise RepositoryError(f"failed to save snapshot for person_id={person_id}") from exc

    def load_snapshot(self, person_id: int) -> bytes | None:
        person_id = self._validate_person_id(person_id)
        self.initialize()
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT image_jpeg FROM gallery_person_snapshot WHERE person_id = ?",
                (person_id,),
            ).fetchone()
            return None if row is None else bytes(row[0])
        finally:
            connection.close()

    def load_snapshots(self) -> dict[int, bytes]:
        self.initialize()
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT person_id, image_jpeg FROM gallery_person_snapshot"
            ).fetchall()
            return {int(person_id): bytes(image_jpeg) for person_id, image_jpeg in rows}
        finally:
            connection.close()

    def clear(self) -> None:
        """Delete all people and embeddings without resetting the ID sequence."""

        self.initialize()
        try:
            with self._transaction() as connection:
                connection.execute("DELETE FROM gallery_person")
        except sqlite3.Error as exc:
            raise RepositoryError(
                f"failed to clear Gallery database: {self.path}"
            ) from exc

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(self.path))
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _ensure_next_person_id(self, connection: sqlite3.Connection) -> int:
        max_person_id = connection.execute(
            "SELECT COALESCE(MAX(person_id), 0) FROM gallery_person"
        ).fetchone()[0]
        row = connection.execute(
            "SELECT value FROM gallery_meta WHERE key = ?",
            (_NEXT_PERSON_ID_KEY,),
        ).fetchone()
        if row is None:
            next_person_id = int(max_person_id) + 1
            connection.execute(
                "INSERT INTO gallery_meta(key, value) VALUES (?, ?)",
                (_NEXT_PERSON_ID_KEY, next_person_id),
            )
            return next_person_id

        value = row[0]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise RepositoryError(
                "gallery_meta.next_person_id is invalid; refusing to allocate IDs"
            )
        if value <= int(max_person_id):
            value = int(max_person_id) + 1
            connection.execute(
                "UPDATE gallery_meta SET value = ? WHERE key = ?",
                (value, _NEXT_PERSON_ID_KEY),
            )
        return value

    @staticmethod
    def _validate_person_id(person_id: int) -> int:
        if isinstance(person_id, bool) or not isinstance(person_id, int) or person_id < 1:
            raise RepositoryError("person_id must be a positive integer")
        return person_id

    @staticmethod
    def _validate_label(label: str, person_id: int) -> str:
        if not isinstance(label, str) or not label.strip():
            raise RepositoryError(f"person_id={person_id} has an invalid label")
        return label

    @classmethod
    def _encode_embedding(cls, embedding: np.ndarray, *, context: str) -> bytes:
        array = np.asarray(embedding)
        if array.dtype != np.float32:
            raise RepositoryError(f"{context} must use dtype float32")
        if array.shape != (EMBEDDING_DIMENSION,):
            raise RepositoryError(
                f"{context} must have shape ({EMBEDDING_DIMENSION},), got {array.shape}"
            )
        if not np.isfinite(array).all():
            raise RepositoryError(f"{context} contains non-finite values")
        norm = float(np.linalg.norm(array))
        if not np.isclose(norm, 1.0, atol=1e-3):
            raise RepositoryError(f"{context} must be L2 normalized")
        return np.asarray(array, dtype="<f4", order="C").tobytes()

    @staticmethod
    def _encode_zero_placeholder() -> bytes:
        """Encode the legacy-schema placeholder for a Face-only identity."""

        return np.zeros((EMBEDDING_DIMENSION,), dtype="<f4").tobytes()

    @staticmethod
    def _normalized_centroid(references: Sequence[np.ndarray]) -> np.ndarray:
        if not references:
            return np.empty((0,), dtype=np.float32)
        values = np.stack(references, axis=0).astype(np.float32, copy=False)
        centroid = np.mean(values, axis=0)
        norm = float(np.linalg.norm(centroid))
        if not np.isfinite(norm) or norm <= np.finfo(np.float32).eps:
            raise RepositoryError("Face references produce an invalid centroid")
        return np.asarray(centroid / norm, dtype=np.float32)

    @classmethod
    def _decode_embedding(
        cls,
        blob: bytes,
        dimension: int,
        dtype: str,
        *,
        context: str,
    ) -> np.ndarray:
        if dimension != EMBEDDING_DIMENSION or dtype != EMBEDDING_DTYPE:
            raise RepositoryError(
                f"{context} metadata must be dimension=512 and dtype=float32"
            )
        if not isinstance(blob, (bytes, bytearray, memoryview)):
            raise RepositoryError(f"{context} BLOB has an invalid type")
        raw = bytes(blob)
        if len(raw) != _EMBEDDING_BYTES:
            raise RepositoryError(
                f"{context} BLOB has invalid length {len(raw)}; expected {_EMBEDDING_BYTES}"
            )
        array = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
        if array.shape != (EMBEDDING_DIMENSION,) or not np.isfinite(array).all():
            raise RepositoryError(f"{context} contains invalid float32 data")
        norm = float(np.linalg.norm(array))
        if not np.isclose(norm, 1.0, atol=1e-3):
            raise RepositoryError(f"{context} is not L2 normalized")
        return array
